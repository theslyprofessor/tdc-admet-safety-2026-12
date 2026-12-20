"""Zero-leakage multi-family regression model suite for TDC ADMET benchmarks.

All preprocessors (median imputer, zero-variance mask, QuantileTransformer, StandardScaler,
PCA, TruncatedSVD, and target z-standardizer) are fit strictly on `tr_idx` per fold / per seed.

STRICT ZERO BIOASSAY SUPERVISION:
  Only CheMeleon (PubChem 1M Mordred), ZINC15 2M self-supervised GINs, frozen MoLFormer-XL,
  frozen ChemBERTa-77M-MTR/MLM, and deterministic RDKit descriptors/fingerprints are used.

Model families (21 diverse candidates across 6 families):
  - Multi-Kernel Hybrid SVR / KRR (3):
      svr_hybrid_all, svr_hybrid_lap, krr_hybrid_all
  - Single-View Kernel SVR / KRR (6):
      svr_ruzicka_fp, svr_chemeleon, svr_gin, svr_seq_emb, svr_desc_lap, krr_chemeleon
  - Bagged Trees (3):
      et_maplight_gnn, et_maplight_big, rf_maplight_gnn
  - GBDT Family (5):
      cb_maplight_gnn, cb_multi_all, lgbm_maplight_gnn, lgbm_multi_gnn, xgb_multi_gnn
  - Neural Tabular + Fine-Tuned Zero-Bioassay GNNs (3):
      res_mlp_all, ft_chemeleon_reg, ft_gin_ctx_fused
  - Multi-Modal Linear (1):
      ridge_multimodal
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from cv_utils import clean_fit_transform_multi, laplacian_kernel_fast, rbf_kernel_fast
from gnn_backbones import PretrainedGIN, collate_gin_graphs
from models import (
    WEIGHTS_DIR,
    CheMeleonRegClassifier,
    GINFusedClassifier,
    ResTabularMLP,
    _collate_vm,
    assemble_views,
    extract_chemeleon_atom_vm,
)

ALL_REG_MODEL_NAMES = [
    "svr_hybrid_all",
    "svr_hybrid_lap",
    "krr_hybrid_all",
    "svr_ruzicka_fp",
    "svr_chemeleon",
    "svr_gin",
    "svr_seq_emb",
    "svr_desc_lap",
    "krr_chemeleon",
    "et_maplight_gnn",
    "et_maplight_big",
    "rf_maplight_gnn",
    "cb_maplight_gnn",
    "cb_multi_all",
    "lgbm_maplight_gnn",
    "lgbm_multi_gnn",
    "xgb_multi_gnn",
    "res_mlp_all",
    "ft_chemeleon_reg",
    "ft_gin_ctx_fused",
    "ridge_multimodal",
]

REG_MODEL_FAMILIES = {
    "svr_hybrid": ["svr_hybrid_all", "svr_hybrid_lap", "krr_hybrid_all"],
    "kernel_view": [
        "svr_ruzicka_fp",
        "svr_chemeleon",
        "svr_gin",
        "svr_seq_emb",
        "svr_desc_lap",
        "krr_chemeleon",
    ],
    "bagged": ["et_maplight_gnn", "et_maplight_big", "rf_maplight_gnn"],
    "gbdt": [
        "cb_maplight_gnn",
        "cb_multi_all",
        "lgbm_maplight_gnn",
        "lgbm_multi_gnn",
        "xgb_multi_gnn",
    ],
    "gnn_nn": ["ft_chemeleon_reg", "ft_gin_ctx_fused", "res_mlp_all"],
    "linear": ["ridge_multimodal"],
}

FP_KERNEL_REG_MODELS = {"svr_ruzicka_fp", "svr_hybrid_all", "svr_hybrid_lap", "krr_hybrid_all"}
CHEMELEON_FT_REG_MODELS = {"ft_chemeleon_reg"}
GIN_FT_REG_MODELS = {"ft_gin_ctx_fused"}


def _reg_loss(pred: torch.Tensor, target: torch.Tensor, metric: str) -> torch.Tensor:
    if metric == "mae":
        return F.smooth_l1_loss(pred, target, beta=0.20)
    return F.smooth_l1_loss(pred, target, beta=0.50)


def _train_predict_res_mlp_reg(
    X_tr: np.ndarray,
    y_z: np.ndarray,
    X_evs: list[np.ndarray],
    metric: str,
    seed: int,
) -> list[np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = X_tr.shape[0]
    hidden = 256 if n < 600 else 384
    batch_size = 32 if n < 600 else (64 if n < 3000 else 128)
    epochs = 26 if n < 3000 else 20
    swa_last = 6

    model = ResTabularMLP(X_tr.shape[1], hidden=hidden, drop=0.35)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=3.0e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    X_t = torch.from_numpy(X_tr)
    y_t = torch.from_numpy(y_z.astype(np.float32))
    ev_ts = [torch.from_numpy(x) for x in X_evs]

    rng = np.random.default_rng(seed)
    ev_preds = [np.zeros(len(x), dtype=np.float64) for x in X_evs]
    n_swa = 0

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_t[idx] + 0.03 * torch.randn_like(X_t[idx])
            yb = y_t[idx]
            opt.zero_grad(set_to_none=True)
            loss = _reg_loss(model(xb), yb, metric)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep >= epochs - swa_last:
            model.eval()
            with torch.no_grad():
                for ei, xe in enumerate(ev_ts):
                    ev_preds[ei] += model(xe).numpy()
            n_swa += 1
    return [(p / n_swa).astype(np.float64) for p in ev_preds]


def _train_predict_chemeleon_reg(
    vm_all: list[torch.Tensor],
    tr_idx: np.ndarray,
    y_z: np.ndarray,
    eval_idxs: list[np.ndarray],
    Dtr: np.ndarray,
    Devs: list[np.ndarray],
    wo_w: torch.Tensor,
    wo_b: torch.Tensor,
    metric: str,
    seed: int,
) -> list[np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(tr_idx)
    batch_size = 32 if n < 600 else (64 if n < 3000 else 128)
    epochs = 14 if n < 600 else (12 if n < 3000 else 10)
    swa_last = 4

    model = CheMeleonRegClassifier(wo_w, wo_b, desc_dim=Dtr.shape[1], drop=0.38)
    wo_params = list(model.W_o.parameters())
    wo_ids = {id(p) for p in wo_params}
    head_params = [p for p in model.parameters() if id(p) not in wo_ids]
    opt = torch.optim.AdamW(
        [
            {"params": wo_params, "lr": 5e-5, "weight_decay": 5e-2},
            {"params": head_params, "lr": 8e-4, "weight_decay": 3e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    y_t = torch.from_numpy(y_z.astype(np.float32))
    Dtr_t = torch.from_numpy(Dtr)
    Devs_t = [torch.from_numpy(x) for x in Devs]

    rng = np.random.default_rng(seed)
    ev_preds = [np.zeros(len(e), dtype=np.float64) for e in eval_idxs]
    n_swa = 0

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            b_local = perm[i : i + batch_size]
            b_global = tr_idx[b_local]
            xs, bidx, ng = _collate_vm([vm_all[g] for g in b_global])
            db = Dtr_t[b_local] + 0.03 * torch.randn_like(Dtr_t[b_local])
            yb = y_t[b_local]
            opt.zero_grad(set_to_none=True)
            loss = _reg_loss(model(xs, bidx, ng, db), yb, metric)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
        sched.step()
        if ep >= epochs - swa_last:
            model.eval()
            with torch.no_grad():
                for ei, e_idx in enumerate(eval_idxs):
                    preds = []
                    for j in range(0, len(e_idx), 128):
                        sl = e_idx[j : j + 128]
                        xs, bidx, ng = _collate_vm([vm_all[g] for g in sl])
                        db = Devs_t[ei][j : j + 128]
                        preds.append(model(xs, bidx, ng, db).numpy())
                    ev_preds[ei] += np.concatenate(preds)
            n_swa += 1
    return [(p / n_swa).astype(np.float64) for p in ev_preds]


def _train_predict_gin_fused_reg(
    gin_all,
    tr_idx: np.ndarray,
    y_z: np.ndarray,
    eval_idxs: list[np.ndarray],
    Dtr: np.ndarray,
    Devs: list[np.ndarray],
    ckpt_name: str,
    metric: str,
    seed: int,
) -> list[np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(tr_idx)
    batch_size = 32 if n < 600 else (64 if n < 3000 else 128)
    epochs = 18 if n < 600 else (14 if n < 3000 else 10)
    swa_last = 4

    backbone = PretrainedGIN.from_checkpoint(WEIGHTS_DIR / "pretrain_gnns" / f"{ckpt_name}.pth", drop_ratio=0.25)
    model = GINFusedClassifier(backbone, desc_dim=Dtr.shape[1], drop=0.35)
    bb_params = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb_params}
    head_params = [p for p in model.parameters() if id(p) not in bb_ids]
    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": 1.2e-4, "weight_decay": 2e-2},
            {"params": head_params, "lr": 1.0e-3, "weight_decay": 2e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    y_t = torch.from_numpy(y_z.astype(np.float32))
    Dtr_t = torch.from_numpy(Dtr)
    Devs_t = [torch.from_numpy(x) for x in Devs]

    rng = np.random.default_rng(seed)
    ev_preds = [np.zeros(len(e), dtype=np.float64) for e in eval_idxs]
    n_swa = 0

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            b_local = perm[i : i + batch_size]
            b_global = tr_idx[b_local]
            batch = collate_gin_graphs([gin_all[g] for g in b_global])
            db = Dtr_t[b_local] + 0.03 * torch.randn_like(Dtr_t[b_local])
            yb = y_t[b_local]
            opt.zero_grad(set_to_none=True)
            loss = _reg_loss(model(*batch, db), yb, metric)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep >= epochs - swa_last:
            model.eval()
            with torch.no_grad():
                for ei, e_idx in enumerate(eval_idxs):
                    preds = []
                    for j in range(0, len(e_idx), 128):
                        sl = e_idx[j : j + 128]
                        batch = collate_gin_graphs([gin_all[g] for g in sl])
                        db = Devs_t[ei][j : j + 128]
                        preds.append(model(*batch, db).numpy())
                    ev_preds[ei] += np.concatenate(preds)
            n_swa += 1
    return [(p / n_swa).astype(np.float64) for p in ev_preds]


def fit_predict_all_reg(
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    eval_idxs: list[np.ndarray],
    views_all,
    rdkit_fp: np.ndarray,
    K_fp_full: np.ndarray | None,
    vm_all: list[torch.Tensor] | None,
    wo_w: torch.Tensor | None,
    wo_b: torch.Tensor | None,
    gin_graphs_all,
    metric: str,
    seed: int,
    active_models: set[str] | None = None,
) -> dict[str, list[np.ndarray]]:
    desc, fp_ml, fp_multi, seq_emb, cm_all, gin_all = views_all
    out: dict[str, list[np.ndarray]] = {}
    n_tr = len(tr_idx)

    def want(name: str) -> bool:
        return active_models is None or name in active_models

    # Fit target standardization STRICTLY on tr_idx for scale-invariant loss/regularization
    y_tr_f = np.asarray(y_tr, dtype=np.float64)
    y_mu = float(np.mean(y_tr_f))
    y_sd = float(np.std(y_tr_f))
    if y_sd < 1e-8:
        y_sd = 1.0
    y_z = ((y_tr_f - y_mu) / y_sd).astype(np.float64)

    def _unscale(plist: list[np.ndarray]) -> list[np.ndarray]:
        return [(np.asarray(p, dtype=np.float64) * y_sd + y_mu) for p in plist]

    # 1. Fit feature preprocessors STRICTLY on tr_idx
    Dtr, Devs = clean_fit_transform_multi(desc[tr_idx], [desc[e] for e in eval_idxs])
    qt = QuantileTransformer(n_quantiles=min(300, max(10, n_tr)), output_distribution="normal", random_state=seed)
    Dtr_q = qt.fit_transform(Dtr).astype(np.float32)
    Devs_q = [qt.transform(d).astype(np.float32) for d in Devs]

    sc_d = StandardScaler()
    Ds_tr = sc_d.fit_transform(Dtr_q).astype(np.float32)
    Ds_evs = [sc_d.transform(d).astype(np.float32) for d in Devs_q]

    sc_cm = StandardScaler()
    CM_tr = sc_cm.fit_transform(cm_all[tr_idx]).astype(np.float32)
    CM_evs = [sc_cm.transform(cm_all[e]).astype(np.float32) for e in eval_idxs]

    sc_gin = StandardScaler()
    GIN_tr = sc_gin.fit_transform(gin_all[tr_idx]).astype(np.float32)
    GIN_evs = [sc_gin.transform(gin_all[e]).astype(np.float32) for e in eval_idxs]

    sc_seq = StandardScaler()
    SEQ_tr = sc_seq.fit_transform(seq_emb[tr_idx]).astype(np.float32)
    SEQ_evs = [sc_seq.transform(seq_emb[e]).astype(np.float32) for e in eval_idxs]

    need_pca = any(
        want(m)
        for m in (
            "cb_maplight_gnn",
            "cb_multi_all",
            "lgbm_maplight_gnn",
            "lgbm_multi_gnn",
            "xgb_multi_gnn",
            "et_maplight_gnn",
            "et_maplight_big",
            "rf_maplight_gnn",
            "res_mlp_all",
        )
    )
    if need_pca:
        k_cm = min(96, n_tr - 2, CM_tr.shape[1])
        p_cm = PCA(k_cm, random_state=seed)
        CM_p_tr = p_cm.fit_transform(CM_tr).astype(np.float32)
        CM_p_evs = [p_cm.transform(x).astype(np.float32) for x in CM_evs]

        k_gin = min(64, n_tr - 2, GIN_tr.shape[1])
        p_gin = PCA(k_gin, random_state=seed)
        GIN_p_tr = p_gin.fit_transform(GIN_tr).astype(np.float32)
        GIN_p_evs = [p_gin.transform(x).astype(np.float32) for x in GIN_evs]

        k_seq = min(64, n_tr - 2, SEQ_tr.shape[1])
        p_seq = PCA(k_seq, random_state=seed)
        SEQ_p_tr = p_seq.fit_transform(SEQ_tr).astype(np.float32)
        SEQ_p_evs = [p_seq.transform(x).astype(np.float32) for x in SEQ_evs]

    # --- A. Precomputed Kernel SVR & KRR ---
    need_any_k = any(
        want(m)
        for m in (
            "svr_hybrid_all",
            "svr_hybrid_lap",
            "krr_hybrid_all",
            "svr_chemeleon",
            "svr_gin",
            "svr_seq_emb",
            "svr_desc_lap",
            "krr_chemeleon",
        )
    )
    svr_eps = 0.03 if metric == "mae" else 0.08

    if want("svr_ruzicka_fp"):
        K_tr = K_fp_full[np.ix_(tr_idx, tr_idx)]
        m = SVR(C=3.0, epsilon=svr_eps, kernel="precomputed", cache_size=1000).fit(K_tr, y_z)
        out["svr_ruzicka_fp"] = _unscale([m.predict(K_fp_full[np.ix_(e, tr_idx)]) for e in eval_idxs])

    if need_any_k:
        gd = 1.0 / Ds_tr.shape[1]
        gcm = 1.0 / CM_tr.shape[1]
        ggin = 1.0 / GIN_tr.shape[1]
        gseq = 1.0 / SEQ_tr.shape[1]

        if any(want(m) for m in ("svr_chemeleon", "krr_chemeleon", "svr_hybrid_all", "svr_hybrid_lap", "krr_hybrid_all")):
            K_cm_tr = rbf_kernel_fast(CM_tr, CM_tr, gcm)
            K_cm_evs = [rbf_kernel_fast(x, CM_tr, gcm) for x in CM_evs]
        if any(want(m) for m in ("svr_gin", "svr_hybrid_all", "svr_hybrid_lap", "krr_hybrid_all")):
            K_gin_tr = rbf_kernel_fast(GIN_tr, GIN_tr, ggin)
            K_gin_evs = [rbf_kernel_fast(x, GIN_tr, ggin) for x in GIN_evs]
        if any(want(m) for m in ("svr_seq_emb", "svr_hybrid_all", "svr_hybrid_lap", "krr_hybrid_all")):
            K_seq_tr = rbf_kernel_fast(SEQ_tr, SEQ_tr, gseq)
            K_seq_evs = [rbf_kernel_fast(x, SEQ_tr, gseq) for x in SEQ_evs]
        if any(want(m) for m in ("svr_desc_lap", "svr_hybrid_lap")):
            K_dlap_tr = laplacian_kernel_fast(Ds_tr, Ds_tr, gd * 0.8)
            K_dlap_evs = [laplacian_kernel_fast(x, Ds_tr, gd * 0.8) for x in Ds_evs]
        if any(want(m) for m in ("svr_hybrid_all", "krr_hybrid_all")):
            K_drbf_tr = rbf_kernel_fast(Ds_tr, Ds_tr, gd)
            K_drbf_evs = [rbf_kernel_fast(x, Ds_tr, gd) for x in Ds_evs]

    if want("svr_chemeleon"):
        m = SVR(C=3.0, epsilon=svr_eps, kernel="precomputed", cache_size=1000).fit(K_cm_tr, y_z)
        out["svr_chemeleon"] = _unscale([m.predict(k) for k in K_cm_evs])

    if want("krr_chemeleon"):
        m = KernelRidge(alpha=0.25, kernel="precomputed").fit(K_cm_tr, y_z)
        out["krr_chemeleon"] = _unscale([m.predict(k) for k in K_cm_evs])

    if want("svr_gin"):
        m = SVR(C=3.0, epsilon=svr_eps, kernel="precomputed", cache_size=1000).fit(K_gin_tr, y_z)
        out["svr_gin"] = _unscale([m.predict(k) for k in K_gin_evs])

    if want("svr_seq_emb"):
        m = SVR(C=3.0, epsilon=svr_eps, kernel="precomputed", cache_size=1000).fit(K_seq_tr, y_z)
        out["svr_seq_emb"] = _unscale([m.predict(k) for k in K_seq_evs])

    if want("svr_desc_lap"):
        m = SVR(C=2.5, epsilon=svr_eps, kernel="precomputed", cache_size=1000).fit(K_dlap_tr, y_z)
        out["svr_desc_lap"] = _unscale([m.predict(k) for k in K_dlap_evs])

    if want("svr_hybrid_all") or want("krr_hybrid_all"):
        K_hyb_tr = (
            0.34 * K_fp_full[np.ix_(tr_idx, tr_idx)]
            + 0.14 * K_drbf_tr
            + 0.24 * K_cm_tr
            + 0.14 * K_gin_tr
            + 0.14 * K_seq_tr
        )
        K_hyb_evs = [
            0.34 * K_fp_full[np.ix_(e, tr_idx)]
            + 0.14 * K_drbf_evs[i]
            + 0.24 * K_cm_evs[i]
            + 0.14 * K_gin_evs[i]
            + 0.14 * K_seq_evs[i]
            for i, e in enumerate(eval_idxs)
        ]
        if want("svr_hybrid_all"):
            m = SVR(C=3.5, epsilon=svr_eps, kernel="precomputed", cache_size=1000).fit(K_hyb_tr, y_z)
            out["svr_hybrid_all"] = _unscale([m.predict(k) for k in K_hyb_evs])
        if want("krr_hybrid_all"):
            m = KernelRidge(alpha=0.20, kernel="precomputed").fit(K_hyb_tr, y_z)
            out["krr_hybrid_all"] = _unscale([m.predict(k) for k in K_hyb_evs])

    if want("svr_hybrid_lap"):
        K_lap_tr = (
            0.32 * K_fp_full[np.ix_(tr_idx, tr_idx)]
            + 0.18 * K_dlap_tr
            + 0.22 * K_cm_tr
            + 0.12 * K_gin_tr
            + 0.16 * K_seq_tr
        )
        K_lap_evs = [
            0.32 * K_fp_full[np.ix_(e, tr_idx)]
            + 0.18 * K_dlap_evs[i]
            + 0.22 * K_cm_evs[i]
            + 0.12 * K_gin_evs[i]
            + 0.16 * K_seq_evs[i]
            for i, e in enumerate(eval_idxs)
        ]
        m = SVR(C=3.0, epsilon=svr_eps, kernel="precomputed", cache_size=1000).fit(K_lap_tr, y_z)
        out["svr_hybrid_lap"] = _unscale([m.predict(k) for k in K_lap_evs])

    # --- B. Multi-Modal L2 Linear ---
    if want("ridge_multimodal") or want("res_mlp_all"):
        k_svd = min(192, n_tr - 2, fp_multi.shape[1] - 1)
        svd = TruncatedSVD(n_components=k_svd, random_state=seed)
        FP_s_tr = svd.fit_transform(np.log1p(np.maximum(fp_multi[tr_idx], 0.0))).astype(np.float32)
        FP_s_evs = [svd.transform(np.log1p(np.maximum(fp_multi[e], 0.0))).astype(np.float32) for e in eval_idxs]
        sc_fp = StandardScaler()
        FP_s_tr = sc_fp.fit_transform(FP_s_tr).astype(np.float32)
        FP_s_evs = [sc_fp.transform(x).astype(np.float32) for x in FP_s_evs]

    if want("ridge_multimodal"):
        X_r_tr = np.hstack([Ds_tr, FP_s_tr, CM_tr, GIN_tr, SEQ_tr])
        X_r_evs = [np.hstack([Ds_evs[i], FP_s_evs[i], CM_evs[i], GIN_evs[i], SEQ_evs[i]]) for i in range(len(eval_idxs))]
        alpha = max(100.0, 0.25 * X_r_tr.shape[1])
        m = Ridge(alpha=alpha, random_state=seed).fit(X_r_tr, y_z)
        out["ridge_multimodal"] = _unscale([m.predict(x) for x in X_r_evs])

    # --- C. Bagged Trees & GBDTs ---
    if any(want(m) for m in ("cb_maplight_gnn", "lgbm_maplight_gnn", "et_maplight_gnn", "rf_maplight_gnn")):
        X_ml_tr = np.hstack([Dtr_q, fp_ml[tr_idx], CM_p_tr, GIN_p_tr, SEQ_p_tr])
        X_ml_evs = [
            np.hstack([Devs_q[i], fp_ml[e], CM_p_evs[i], GIN_p_evs[i], SEQ_p_evs[i]])
            for i, e in enumerate(eval_idxs)
        ]

    cb_loss = "MAE" if metric == "mae" else "RMSE"
    lgb_obj_1 = "regression_l1" if metric == "mae" else "huber"
    lgb_obj_2 = "regression_l1" if metric == "mae" else "regression"
    xgb_obj = "reg:absoluteerror" if metric == "mae" else "reg:squarederror"

    n_iter_cb = 700 if n_tr < 600 else (900 if n_tr < 3500 else 800)
    n_est_lgb = 500 if n_tr < 600 else (750 if n_tr < 3500 else 700)
    n_est_bag = 500 if n_tr < 3000 else 350

    if want("cb_maplight_gnn"):
        cb = CatBoostRegressor(
            loss_function=cb_loss,
            iterations=n_iter_cb,
            learning_rate=0.04,
            depth=5 if n_tr < 600 else 6,
            l2_leaf_reg=6.0,
            rsm=0.25,
            border_count=32,
            random_seed=seed,
            thread_count=8,
            verbose=0,
        )
        cb.fit(X_ml_tr, y_z)
        out["cb_maplight_gnn"] = _unscale([cb.predict(x) for x in X_ml_evs])

    if want("lgbm_maplight_gnn"):
        lgb = LGBMRegressor(
            objective=lgb_obj_1,
            n_estimators=n_est_lgb,
            learning_rate=0.025,
            num_leaves=15 if n_tr < 600 else 31,
            min_child_samples=10 if n_tr < 600 else 18,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.25,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=8,
            verbose=-1,
        )
        lgb.fit(X_ml_tr, y_z)
        out["lgbm_maplight_gnn"] = _unscale([lgb.predict(x) for x in X_ml_evs])

    if want("et_maplight_gnn"):
        et = ExtraTreesRegressor(
            n_estimators=n_est_bag,
            max_features="sqrt",
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
        et.fit(X_ml_tr, y_z)
        out["et_maplight_gnn"] = _unscale([et.predict(x) for x in X_ml_evs])

    if want("rf_maplight_gnn"):
        rf = RandomForestRegressor(
            n_estimators=n_est_bag,
            max_features="sqrt",
            min_samples_leaf=2,
            random_state=seed + 31,
            n_jobs=-1,
        )
        rf.fit(X_ml_tr, y_z)
        out["rf_maplight_gnn"] = _unscale([rf.predict(x) for x in X_ml_evs])

    if want("et_maplight_big"):
        X_etb_tr = np.hstack([Dtr_q, fp_ml[tr_idx], rdkit_fp[tr_idx], CM_p_tr, GIN_p_tr, SEQ_p_tr])
        X_etb_evs = [
            np.hstack([Devs_q[i], fp_ml[e], rdkit_fp[e], CM_p_evs[i], GIN_p_evs[i], SEQ_p_evs[i]])
            for i, e in enumerate(eval_idxs)
        ]
        etb = ExtraTreesRegressor(
            n_estimators=n_est_bag + 100,
            max_features="sqrt",
            min_samples_leaf=1 if n_tr < 2500 else 2,
            random_state=seed + 71,
            n_jobs=-1,
        )
        etb.fit(X_etb_tr, y_z)
        out["et_maplight_big"] = _unscale([etb.predict(x) for x in X_etb_evs])

    if any(want(m) for m in ("cb_multi_all", "lgbm_multi_gnn", "xgb_multi_gnn")):
        fp_tr = fp_multi[tr_idx]
        min_cnt = max(3.0, 0.004 * n_tr) if n_tr >= 2500 else max(2.0, 0.002 * n_tr)
        nz = fp_tr.sum(axis=0) > min_cnt
        X_all_tr = np.hstack([Dtr_q, fp_tr[:, nz], CM_p_tr, GIN_p_tr, SEQ_p_tr])
        X_all_evs = [
            np.hstack([Devs_q[i], fp_multi[e][:, nz], CM_p_evs[i], GIN_p_evs[i], SEQ_p_evs[i]])
            for i, e in enumerate(eval_idxs)
        ]

    if want("cb_multi_all"):
        cb2 = CatBoostRegressor(
            loss_function=cb_loss,
            iterations=n_iter_cb,
            learning_rate=0.04,
            depth=5 if n_tr < 600 else 6,
            l2_leaf_reg=8.0,
            rsm=0.20,
            border_count=32,
            random_seed=seed + 17,
            thread_count=8,
            verbose=0,
        )
        cb2.fit(X_all_tr, y_z)
        out["cb_multi_all"] = _unscale([cb2.predict(x) for x in X_all_evs])

    if want("lgbm_multi_gnn"):
        lgb2 = LGBMRegressor(
            objective=lgb_obj_2,
            n_estimators=n_est_lgb,
            learning_rate=0.025,
            num_leaves=15 if n_tr < 600 else 31,
            min_child_samples=10 if n_tr < 600 else 18,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.20,
            reg_alpha=1.0,
            reg_lambda=6.0,
            random_state=seed + 17,
            n_jobs=8,
            verbose=-1,
        )
        lgb2.fit(X_all_tr, y_z)
        out["lgbm_multi_gnn"] = _unscale([lgb2.predict(x) for x in X_all_evs])

    if want("xgb_multi_gnn"):
        xgb = XGBRegressor(
            objective=xgb_obj,
            n_estimators=n_est_lgb,
            learning_rate=0.025,
            max_depth=4 if n_tr < 600 else 5,
            min_child_weight=3 if n_tr < 600 else 5,
            subsample=0.8,
            colsample_bytree=0.20,
            reg_alpha=1.0,
            reg_lambda=5.0,
            tree_method="hist",
            random_state=seed + 23,
            n_jobs=8,
        )
        xgb.fit(X_all_tr, y_z)
        out["xgb_multi_gnn"] = _unscale([xgb.predict(x) for x in X_all_evs])

    # --- D. Residual Tabular MLP & Fine-Tuned Zero-Bioassay GNNs ---
    if want("res_mlp_all"):
        X_nn_tr = np.hstack([Ds_tr, FP_s_tr, CM_p_tr, GIN_p_tr, SEQ_p_tr]).astype(np.float32)
        X_nn_evs = [
            np.hstack([Ds_evs[i], FP_s_evs[i], CM_p_evs[i], GIN_p_evs[i], SEQ_p_evs[i]]).astype(np.float32)
            for i in range(len(eval_idxs))
        ]
        out["res_mlp_all"] = _unscale(_train_predict_res_mlp_reg(X_nn_tr, y_z, X_nn_evs, metric=metric, seed=seed))

    if want("ft_chemeleon_reg") and vm_all is not None and wo_w is not None and wo_b is not None:
        out["ft_chemeleon_reg"] = _unscale(
            _train_predict_chemeleon_reg(
                vm_all=vm_all,
                tr_idx=tr_idx,
                y_z=y_z,
                eval_idxs=eval_idxs,
                Dtr=Ds_tr,
                Devs=Ds_evs,
                wo_w=wo_w,
                wo_b=wo_b,
                metric=metric,
                seed=seed + 101,
            )
        )

    if want("ft_gin_ctx_fused") and gin_graphs_all is not None:
        out["ft_gin_ctx_fused"] = _unscale(
            _train_predict_gin_fused_reg(
                gin_all=gin_graphs_all,
                tr_idx=tr_idx,
                y_z=y_z,
                eval_idxs=eval_idxs,
                Dtr=Ds_tr,
                Devs=Ds_evs,
                ckpt_name="contextpred",
                metric=metric,
                seed=seed + 201,
            )
        )

    return out
