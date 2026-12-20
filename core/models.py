"""Zero-leakage multi-family model suite for TDC ADMET binary classification benchmarks.

All preprocessors (median imputer, zero-variance mask, QuantileTransformer, StandardScaler,
PCA, TruncatedSVD) are fit strictly on `tr_idx` per fold / per seed.

Model families (22 diverse candidates):
  - Precomputed Multi-Kernel SVMs (8):
      svc_ruzicka_fp, svc_chemeleon, svc_gin, svc_seq_emb, svc_desc_lap,
      svc_hybrid_all, svc_hybrid_lap, svc_hybrid_c5
  - L2-Regularized Multi-Modal Linear (2):
      logreg_multimodal, logreg_gnn_seq
  - GBDT Family (5):
      cb_maplight_gnn, cb_multi_all, lgbm_maplight_gnn, lgbm_multi_gnn, xgb_multi_gnn
  - Bagged Trees (3):
      et_maplight_gnn, et_maplight_big, rf_maplight_gnn
  - Neural Tabular + Fine-Tuned Zero-Bioassay GNNs (4):
      res_mlp_all, ft_chemeleon_reg, ft_gin_ctx_fused, ft_gin_mask_fused
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.special import expit
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from cv_utils import clean_fit_transform_multi, laplacian_kernel_fast, rbf_kernel_fast

SUITE_DIR = Path(__file__).resolve().parent.parent
HERG_DIR = SUITE_DIR.parent / "tdc-herg"
WEIGHTS_DIR = HERG_DIR / "weights"
if str(HERG_DIR) not in sys.path:
    sys.path.insert(0, str(HERG_DIR))

from gnn_backbones import (
    CheMeleonDMPNN,
    PretrainedGIN,
    collate_gin_graphs,
    smiles_to_dmpnn_graph,
    smiles_to_gin_graph,
)

ALL_MODEL_NAMES = [
    "svc_ruzicka_fp",
    "svc_chemeleon",
    "svc_gin",
    "svc_seq_emb",
    "svc_desc_lap",
    "svc_hybrid_all",
    "svc_hybrid_lap",
    "svc_hybrid_c5",
    "logreg_multimodal",
    "logreg_gnn_seq",
    "cb_maplight_gnn",
    "cb_multi_all",
    "lgbm_maplight_gnn",
    "lgbm_multi_gnn",
    "xgb_multi_gnn",
    "et_maplight_gnn",
    "et_maplight_big",
    "rf_maplight_gnn",
    "res_mlp_all",
    "ft_chemeleon_reg",
    "ft_gin_ctx_fused",
    "ft_gin_mask_fused",
]

FP_KERNEL_MODELS = {"svc_ruzicka_fp", "svc_hybrid_all", "svc_hybrid_lap", "svc_hybrid_c5"}
CHEMELEON_FT_MODELS = {"ft_chemeleon_reg"}
GIN_FT_MODELS = {"ft_gin_ctx_fused", "ft_gin_mask_fused"}


def assemble_views(blocks: dict[str, np.ndarray], gnn: dict[str, np.ndarray]):
    desc = np.hstack([
        blocks["rdkit2d"],
        blocks["rdkit2d_neutral"],
        blocks["domain_alerts"],
        blocks["erg"],
        blocks["erg_neutral"],
    ]).astype(np.float32)

    fp_maplight = np.hstack([
        blocks["morgan_r2_cnt"],
        blocks["morgan_r2_neutral_cnt"],
        blocks["avalon_cnt"],
        blocks["avalon_neutral_cnt"],
        blocks["maccs"],
    ]).astype(np.float32)

    fp_multi = np.hstack([
        blocks["morgan_r1_cnt"],
        blocks["morgan_r2_cnt"],
        blocks["morgan_r3_cnt"],
        blocks["fmorgan_r2_cnt"],
        blocks["morgan_r2_neutral_cnt"],
        blocks["avalon_cnt"],
        blocks["avalon_neutral_cnt"],
        blocks["rdkit_fp"],
        blocks["atom_pair_cnt"],
        blocks["top_torsion_cnt"],
        blocks["gobbi_2d"],
        blocks["maccs"],
    ]).astype(np.float32)

    seq_emb = np.hstack([
        blocks["molformer"],
        blocks["chemberta_mtr"],
        blocks["chemberta_mlm"],
    ]).astype(np.float32)

    cm_all = np.hstack([
        gnn["chemeleon"],
        gnn["chemeleon_max"],
        gnn["neutral_chemeleon"],
        gnn["neutral_chemeleon_max"],
    ]).astype(np.float32)

    gin_all = np.hstack([
        gnn["gin_contextpred"],
        gnn["gin_masking"],
        gnn["gin_edgepred"],
        gnn["gin_infomax"],
        gnn["neutral_gin_contextpred"],
        gnn["neutral_gin_masking"],
        gnn["neutral_gin_edgepred"],
        gnn["neutral_gin_infomax"],
    ]).astype(np.float32)

    return desc, fp_maplight, fp_multi, seq_emb, cm_all, gin_all


@torch.no_grad()
def extract_chemeleon_atom_vm(smiles_list: list[str]) -> list[torch.Tensor]:
    """Deterministic per-molecule pre-readout atom tensors [N_atoms, 2120] = cat([V, M_final])."""
    cm = CheMeleonDMPNN.from_checkpoint(WEIGHTS_DIR / "chemeleon" / "chemeleon_mp.pt", dropout=0.0).eval()
    vms: list[torch.Tensor] = []
    for s in smiles_list:
        g = smiles_to_dmpnn_graph(s)
        nv = g.V.size(0)
        if g.edge_index.numel() == 0:
            M = torch.zeros((nv, cm.d_h), dtype=g.V.dtype)
        else:
            src, dst = g.edge_index[0], g.edge_index[1]
            H_0 = cm.W_i(torch.cat([g.V[src], g.E], dim=1))
            H = F.relu(H_0)
            for _ in range(1, cm.depth):
                M_node = torch.zeros((nv, cm.d_h), dtype=H.dtype)
                M_node.index_add_(0, dst, H)
                M_edge = M_node[src] - H[g.rev_edge_index]
                H = F.relu(H_0 + cm.W_h(M_edge))
            M = torch.zeros((nv, cm.d_h), dtype=H.dtype)
            M.index_add_(0, dst, H)
        vms.append(torch.cat([g.V, M], dim=1).contiguous().to(torch.float16))
    return vms


def _collate_vm(vm_list: list[torch.Tensor]):
    xs = torch.cat(vm_list, dim=0).to(torch.float32)
    batch = torch.cat([torch.full((t.size(0),), i, dtype=torch.long) for i, t in enumerate(vm_list)])
    return xs, batch, len(vm_list)


class ResTabularMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 384, drop: float = 0.40):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Sequential(
            nn.Dropout(drop * 0.7),
            nn.Linear(hidden, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.act(h + self.block1(h))
        return self.head(h).squeeze(-1)


def _train_predict_res_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_evs: list[np.ndarray],
    seed: int,
) -> list[np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = X_tr.shape[0]
    hidden = 256 if n < 600 else 384
    batch_size = 32 if n < 600 else (128 if n > 3000 else 64)
    epochs = 26
    swa_last = 6

    model = ResTabularMLP(X_tr.shape[1], hidden=hidden, drop=0.40)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=3.0e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    X_t = torch.from_numpy(X_tr)
    y_smooth = torch.from_numpy(y_tr.astype(np.float32) * 0.96 + 0.02)
    ev_ts = [torch.from_numpy(x) for x in X_evs]

    rng = np.random.default_rng(seed)
    ev_preds = [np.zeros(len(x), dtype=np.float64) for x in X_evs]
    n_swa = 0

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_t[idx] + 0.04 * torch.randn_like(X_t[idx])
            yb = y_smooth[idx]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep >= epochs - swa_last:
            model.eval()
            with torch.no_grad():
                for ei, xe in enumerate(ev_ts):
                    ev_preds[ei] += torch.sigmoid(model(xe)).numpy()
            n_swa += 1
    return [(p / n_swa).astype(np.float64) for p in ev_preds]


class CheMeleonRegClassifier(nn.Module):
    def __init__(self, wo_weight: torch.Tensor, wo_bias: torch.Tensor, desc_dim: int, drop: float = 0.42):
        super().__init__()
        d_out, d_in = wo_weight.size(0), wo_weight.size(1)
        self.W_o = nn.Linear(d_in, d_out, bias=True)
        with torch.no_grad():
            self.W_o.weight.copy_(wo_weight)
            self.W_o.bias.copy_(wo_bias)
        self.g_norm = nn.LayerNorm(d_out * 2)
        self.g_proj = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(d_out * 2, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.d_proj = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(desc_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(256, 1),
        )

    def forward(self, vm: torch.Tensor, batch_idx: torch.Tensor, num_graphs: int, desc: torch.Tensor) -> torch.Tensor:
        h_node = F.relu(self.W_o(vm))
        d = h_node.size(1)
        g_sum = torch.zeros((num_graphs, d), dtype=h_node.dtype, device=h_node.device)
        g_sum.index_add_(0, batch_idx, h_node)
        counts = torch.bincount(batch_idx, minlength=num_graphs).clamp(min=1).unsqueeze(1).to(h_node.dtype)
        g_mean = g_sum / counts
        g_max = torch.full((num_graphs, d), -1e4, dtype=h_node.dtype, device=h_node.device)
        g_max.scatter_reduce_(0, batch_idx.unsqueeze(1).expand_as(h_node), h_node, reduce="amax", include_self=False)
        g = self.g_proj(self.g_norm(torch.cat([g_mean, g_max], dim=1)))
        h = torch.cat([g, self.d_proj(desc)], dim=1)
        return self.head(h).squeeze(-1)


def _train_predict_chemeleon_reg(
    vm_all: list[torch.Tensor],
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    eval_idxs: list[np.ndarray],
    Dtr: np.ndarray,
    Devs: list[np.ndarray],
    wo_w: torch.Tensor,
    wo_b: torch.Tensor,
    seed: int,
) -> list[np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(tr_idx)
    batch_size = 32 if n < 600 else (128 if n > 3000 else 64)
    epochs = 14 if n < 600 else 12
    swa_last = 4

    model = CheMeleonRegClassifier(wo_w, wo_b, desc_dim=Dtr.shape[1], drop=0.42)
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

    y_smooth = torch.from_numpy((y_tr.astype(np.float32) * 0.96 + 0.02))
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
            db = Dtr_t[b_local] + 0.04 * torch.randn_like(Dtr_t[b_local])
            yb = y_smooth[b_local]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(xs, bidx, ng, db), yb)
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
                        preds.append(torch.sigmoid(model(xs, bidx, ng, db)).numpy())
                    ev_preds[ei] += np.concatenate(preds)
            n_swa += 1
    return [(p / n_swa).astype(np.float64) for p in ev_preds]


class GINFusedClassifier(nn.Module):
    def __init__(self, backbone: PretrainedGIN, desc_dim: int, drop: float = 0.35):
        super().__init__()
        self.backbone = backbone
        d = backbone.emb_dim
        self.graph_proj = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Dropout(drop),
            nn.Linear(d * 2, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.desc_proj = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(desc_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(256, 1),
        )

    def forward(self, x, edge_index, edge_attr, batch_idx, num_graphs, desc: torch.Tensor) -> torch.Tensor:
        h_node = self.backbone.forward_nodes(x, edge_index, edge_attr)
        d = h_node.size(1)
        g_sum = torch.zeros((num_graphs, d), dtype=h_node.dtype, device=h_node.device)
        g_sum.index_add_(0, batch_idx, h_node)
        counts = torch.bincount(batch_idx, minlength=num_graphs).clamp(min=1).unsqueeze(1).to(h_node.dtype)
        g_mean = g_sum / counts
        g_max = torch.full((num_graphs, d), -1e4, dtype=h_node.dtype, device=h_node.device)
        g_max.scatter_reduce_(0, batch_idx.unsqueeze(1).expand_as(h_node), h_node, reduce="amax", include_self=False)
        g = self.graph_proj(torch.cat([g_mean, g_max], dim=1))
        h = torch.cat([g, self.desc_proj(desc)], dim=1)
        return self.head(h).squeeze(-1)


def _train_predict_gin_fused(
    gin_all,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    eval_idxs: list[np.ndarray],
    Dtr: np.ndarray,
    Devs: list[np.ndarray],
    ckpt_name: str,
    seed: int,
) -> list[np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(tr_idx)
    batch_size = 32 if n < 600 else (128 if n > 3000 else 64)
    epochs = 20 if n < 600 else (12 if n > 3000 else 16)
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

    y_smooth = torch.from_numpy((y_tr.astype(np.float32) * 0.96 + 0.02))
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
            db = Dtr_t[b_local] + 0.04 * torch.randn_like(Dtr_t[b_local])
            yb = y_smooth[b_local]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(*batch, db), yb)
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
                        preds.append(torch.sigmoid(model(*batch, db)).numpy())
                    ev_preds[ei] += np.concatenate(preds)
            n_swa += 1
    return [(p / n_swa).astype(np.float64) for p in ev_preds]


def fit_predict_all(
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
    seed: int,
    active_models: set[str] | None = None,
) -> dict[str, list[np.ndarray]]:
    desc, fp_ml, fp_multi, seq_emb, cm_all, gin_all = views_all
    out: dict[str, list[np.ndarray]] = {}
    n_tr = len(tr_idx)

    def want(name: str) -> bool:
        return active_models is None or name in active_models

    # 1. Fit preprocessors STRICTLY on tr_idx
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

    # PCA projections (safely capped for small N like DILI)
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

    # --- A. Precomputed Kernel SVMs ---
    need_any_k = any(
        want(m)
        for m in (
            "svc_chemeleon",
            "svc_gin",
            "svc_seq_emb",
            "svc_desc_lap",
            "svc_hybrid_all",
            "svc_hybrid_lap",
            "svc_hybrid_c5",
        )
    )
    if want("svc_ruzicka_fp"):
        K_tr = K_fp_full[np.ix_(tr_idx, tr_idx)]
        svc = SVC(C=3.0, kernel="precomputed", random_state=seed)
        svc.fit(K_tr, y_tr)
        out["svc_ruzicka_fp"] = [expit(svc.decision_function(K_fp_full[np.ix_(e, tr_idx)])) for e in eval_idxs]

    if need_any_k:
        gd = 1.0 / Ds_tr.shape[1]
        gcm = 1.0 / CM_tr.shape[1]
        ggin = 1.0 / GIN_tr.shape[1]
        gseq = 1.0 / SEQ_tr.shape[1]

        if any(want(m) for m in ("svc_chemeleon", "svc_hybrid_all", "svc_hybrid_lap", "svc_hybrid_c5")):
            K_cm_tr = rbf_kernel_fast(CM_tr, CM_tr, gcm)
            K_cm_evs = [rbf_kernel_fast(x, CM_tr, gcm) for x in CM_evs]
        if any(want(m) for m in ("svc_gin", "svc_hybrid_all", "svc_hybrid_lap", "svc_hybrid_c5")):
            K_gin_tr = rbf_kernel_fast(GIN_tr, GIN_tr, ggin)
            K_gin_evs = [rbf_kernel_fast(x, GIN_tr, ggin) for x in GIN_evs]
        if any(want(m) for m in ("svc_seq_emb", "svc_hybrid_all", "svc_hybrid_lap", "svc_hybrid_c5")):
            K_seq_tr = rbf_kernel_fast(SEQ_tr, SEQ_tr, gseq)
            K_seq_evs = [rbf_kernel_fast(x, SEQ_tr, gseq) for x in SEQ_evs]
        if any(want(m) for m in ("svc_desc_lap", "svc_hybrid_lap")):
            K_dlap_tr = laplacian_kernel_fast(Ds_tr, Ds_tr, gd * 0.8)
            K_dlap_evs = [laplacian_kernel_fast(x, Ds_tr, gd * 0.8) for x in Ds_evs]
        if any(want(m) for m in ("svc_hybrid_all", "svc_hybrid_c5")):
            K_drbf_tr = rbf_kernel_fast(Ds_tr, Ds_tr, gd)
            K_drbf_evs = [rbf_kernel_fast(x, Ds_tr, gd) for x in Ds_evs]

    if want("svc_chemeleon"):
        svc = SVC(C=3.0, kernel="precomputed", random_state=seed).fit(K_cm_tr, y_tr)
        out["svc_chemeleon"] = [expit(svc.decision_function(k)) for k in K_cm_evs]

    if want("svc_gin"):
        svc = SVC(C=3.0, kernel="precomputed", random_state=seed).fit(K_gin_tr, y_tr)
        out["svc_gin"] = [expit(svc.decision_function(k)) for k in K_gin_evs]

    if want("svc_seq_emb"):
        svc = SVC(C=3.0, kernel="precomputed", random_state=seed).fit(K_seq_tr, y_tr)
        out["svc_seq_emb"] = [expit(svc.decision_function(k)) for k in K_seq_evs]

    if want("svc_desc_lap"):
        svc = SVC(C=2.5, kernel="precomputed", random_state=seed).fit(K_dlap_tr, y_tr)
        out["svc_desc_lap"] = [expit(svc.decision_function(k)) for k in K_dlap_evs]

    if want("svc_hybrid_all"):
        K_tr = (
            0.34 * K_fp_full[np.ix_(tr_idx, tr_idx)]
            + 0.14 * K_drbf_tr
            + 0.24 * K_cm_tr
            + 0.14 * K_gin_tr
            + 0.14 * K_seq_tr
        )
        svc = SVC(C=3.0, kernel="precomputed", random_state=seed).fit(K_tr, y_tr)
        out["svc_hybrid_all"] = [
            expit(
                svc.decision_function(
                    0.34 * K_fp_full[np.ix_(e, tr_idx)]
                    + 0.14 * K_drbf_evs[i]
                    + 0.24 * K_cm_evs[i]
                    + 0.14 * K_gin_evs[i]
                    + 0.14 * K_seq_evs[i]
                )
            )
            for i, e in enumerate(eval_idxs)
        ]

    if want("svc_hybrid_lap"):
        K_tr = (
            0.32 * K_fp_full[np.ix_(tr_idx, tr_idx)]
            + 0.18 * K_dlap_tr
            + 0.22 * K_cm_tr
            + 0.12 * K_gin_tr
            + 0.16 * K_seq_tr
        )
        svc = SVC(C=2.5, kernel="precomputed", random_state=seed).fit(K_tr, y_tr)
        out["svc_hybrid_lap"] = [
            expit(
                svc.decision_function(
                    0.32 * K_fp_full[np.ix_(e, tr_idx)]
                    + 0.18 * K_dlap_evs[i]
                    + 0.22 * K_cm_evs[i]
                    + 0.12 * K_gin_evs[i]
                    + 0.16 * K_seq_evs[i]
                )
            )
            for i, e in enumerate(eval_idxs)
        ]

    if want("svc_hybrid_c5"):
        K_tr = (
            0.38 * K_fp_full[np.ix_(tr_idx, tr_idx)]
            + 0.14 * K_drbf_tr
            + 0.22 * K_cm_tr
            + 0.10 * K_gin_tr
            + 0.16 * K_seq_tr
        )
        svc = SVC(C=5.0, kernel="precomputed", random_state=seed).fit(K_tr, y_tr)
        out["svc_hybrid_c5"] = [
            expit(
                svc.decision_function(
                    0.38 * K_fp_full[np.ix_(e, tr_idx)]
                    + 0.14 * K_drbf_evs[i]
                    + 0.22 * K_cm_evs[i]
                    + 0.10 * K_gin_evs[i]
                    + 0.16 * K_seq_evs[i]
                )
            )
            for i, e in enumerate(eval_idxs)
        ]

    # --- B. L2 Multi-Modal Linear Models (great variance reducer on small N) ---
    if want("logreg_multimodal") or want("res_mlp_all"):
        k_svd = min(192, n_tr - 2, fp_multi.shape[1] - 1)
        svd = TruncatedSVD(n_components=k_svd, random_state=seed)
        FP_s_tr = svd.fit_transform(np.log1p(np.maximum(fp_multi[tr_idx], 0.0))).astype(np.float32)
        FP_s_evs = [svd.transform(np.log1p(np.maximum(fp_multi[e], 0.0))).astype(np.float32) for e in eval_idxs]
        sc_fp = StandardScaler()
        FP_s_tr = sc_fp.fit_transform(FP_s_tr).astype(np.float32)
        FP_s_evs = [sc_fp.transform(x).astype(np.float32) for x in FP_s_evs]

    if want("logreg_multimodal"):
        X_lr_tr = np.hstack([Ds_tr, FP_s_tr, CM_tr, GIN_tr, SEQ_tr])
        X_lr_evs = [np.hstack([Ds_evs[i], FP_s_evs[i], CM_evs[i], GIN_evs[i], SEQ_evs[i]]) for i in range(len(eval_idxs))]
        lr = LogisticRegression(C=0.015, max_iter=1000, random_state=seed)
        lr.fit(X_lr_tr, y_tr)
        out["logreg_multimodal"] = [lr.predict_proba(x)[:, 1] for x in X_lr_evs]

    if want("logreg_gnn_seq"):
        X_lr2_tr = np.hstack([Ds_tr, CM_tr, GIN_tr, SEQ_tr])
        X_lr2_evs = [np.hstack([Ds_evs[i], CM_evs[i], GIN_evs[i], SEQ_evs[i]]) for i in range(len(eval_idxs))]
        lr2 = LogisticRegression(C=0.01, max_iter=1000, random_state=seed)
        lr2.fit(X_lr2_tr, y_tr)
        out["logreg_gnn_seq"] = [lr2.predict_proba(x)[:, 1] for x in X_lr2_evs]

    # --- C. Tree / GBDT Views ---
    if any(want(m) for m in ("cb_maplight_gnn", "lgbm_maplight_gnn", "et_maplight_gnn", "rf_maplight_gnn")):
        X_ml_tr = np.hstack([Dtr_q, fp_ml[tr_idx], CM_p_tr, GIN_p_tr, SEQ_p_tr])
        X_ml_evs = [
            np.hstack([Devs_q[i], fp_ml[e], CM_p_evs[i], GIN_p_evs[i], SEQ_p_evs[i]])
            for i, e in enumerate(eval_idxs)
        ]

    if want("cb_maplight_gnn"):
        cb = CatBoostClassifier(
            iterations=700 if n_tr < 600 else 1000,
            learning_rate=0.04,
            depth=5 if n_tr < 600 else 6,
            l2_leaf_reg=6.0,
            rsm=0.25,
            border_count=32,
            random_seed=seed,
            thread_count=8,
            verbose=0,
        )
        cb.fit(X_ml_tr, y_tr)
        out["cb_maplight_gnn"] = [cb.predict_proba(x)[:, 1] for x in X_ml_evs]

    if want("lgbm_maplight_gnn"):
        lgb = LGBMClassifier(
            n_estimators=500 if n_tr < 600 else 800,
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
        lgb.fit(X_ml_tr, y_tr)
        out["lgbm_maplight_gnn"] = [lgb.predict_proba(x)[:, 1] for x in X_ml_evs]

    if want("et_maplight_gnn"):
        et = ExtraTreesClassifier(
            n_estimators=600,
            max_features="sqrt",
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
        et.fit(X_ml_tr, y_tr)
        out["et_maplight_gnn"] = [et.predict_proba(x)[:, 1] for x in X_ml_evs]

    if want("rf_maplight_gnn"):
        rf = RandomForestClassifier(
            n_estimators=800,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=seed + 31,
            n_jobs=-1,
        )
        rf.fit(X_ml_tr, y_tr)
        out["rf_maplight_gnn"] = [rf.predict_proba(x)[:, 1] for x in X_ml_evs]

    if want("et_maplight_big"):
        X_etb_tr = np.hstack([Dtr_q, fp_ml[tr_idx], rdkit_fp[tr_idx], CM_p_tr, GIN_p_tr, SEQ_p_tr])
        X_etb_evs = [
            np.hstack([Devs_q[i], fp_ml[e], rdkit_fp[e], CM_p_evs[i], GIN_p_evs[i], SEQ_p_evs[i]])
            for i, e in enumerate(eval_idxs)
        ]
        etb = ExtraTreesClassifier(
            n_estimators=1000,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=seed + 71,
            n_jobs=-1,
        )
        etb.fit(X_etb_tr, y_tr)
        out["et_maplight_big"] = [etb.predict_proba(x)[:, 1] for x in X_etb_evs]

    if any(want(m) for m in ("cb_multi_all", "lgbm_multi_gnn", "xgb_multi_gnn")):
        fp_tr = fp_multi[tr_idx]
        min_cnt = max(2.0, 0.002 * n_tr)
        nz = fp_tr.sum(axis=0) > min_cnt
        X_all_tr = np.hstack([Dtr_q, fp_tr[:, nz], CM_p_tr, GIN_p_tr, SEQ_p_tr])
        X_all_evs = [
            np.hstack([Devs_q[i], fp_multi[e][:, nz], CM_p_evs[i], GIN_p_evs[i], SEQ_p_evs[i]])
            for i, e in enumerate(eval_idxs)
        ]

    if want("cb_multi_all"):
        cb2 = CatBoostClassifier(
            iterations=700 if n_tr < 600 else 1000,
            learning_rate=0.04,
            depth=5 if n_tr < 600 else 6,
            l2_leaf_reg=8.0,
            rsm=0.20,
            border_count=32,
            random_seed=seed + 17,
            thread_count=8,
            verbose=0,
        )
        cb2.fit(X_all_tr, y_tr)
        out["cb_multi_all"] = [cb2.predict_proba(x)[:, 1] for x in X_all_evs]

    if want("lgbm_multi_gnn"):
        lgb2 = LGBMClassifier(
            n_estimators=500 if n_tr < 600 else 800,
            learning_rate=0.025,
            num_leaves=15 if n_tr < 600 else 31,
            min_child_samples=10 if n_tr < 600 else 18,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.20,
            reg_alpha=1.5,
            reg_lambda=6.0,
            random_state=seed + 23,
            n_jobs=8,
            verbose=-1,
        )
        lgb2.fit(X_all_tr, y_tr)
        out["lgbm_multi_gnn"] = [lgb2.predict_proba(x)[:, 1] for x in X_all_evs]

    if want("xgb_multi_gnn"):
        xgb = XGBClassifier(
            n_estimators=500 if n_tr < 600 else 800,
            learning_rate=0.025,
            max_depth=4 if n_tr < 600 else 5,
            min_child_weight=3.0,
            subsample=0.8,
            colsample_bytree=0.20,
            reg_alpha=1.0,
            reg_lambda=6.0,
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed + 29,
            n_jobs=8,
        )
        xgb.fit(X_all_tr, y_tr)
        out["xgb_multi_gnn"] = [xgb.predict_proba(x)[:, 1] for x in X_all_evs]

    # --- D. Neural Tabular + Fine-Tuned Zero-Bioassay GNNs ---
    if want("res_mlp_all"):
        X_mlp_tr = np.hstack([Ds_tr, FP_s_tr, CM_p_tr, GIN_p_tr, SEQ_p_tr]).astype(np.float32)
        X_mlp_evs = [
            np.hstack([Ds_evs[i], FP_s_evs[i], CM_p_evs[i], GIN_p_evs[i], SEQ_p_evs[i]]).astype(np.float32)
            for i in range(len(eval_idxs))
        ]
        out["res_mlp_all"] = _train_predict_res_mlp(X_mlp_tr, y_tr, X_mlp_evs, seed=seed)

    if want("ft_chemeleon_reg"):
        out["ft_chemeleon_reg"] = _train_predict_chemeleon_reg(
            vm_all, tr_idx, y_tr, eval_idxs, Ds_tr, Ds_evs, wo_w, wo_b, seed=seed
        )

    if want("ft_gin_ctx_fused"):
        out["ft_gin_ctx_fused"] = _train_predict_gin_fused(
            gin_graphs_all, tr_idx, y_tr, eval_idxs, Ds_tr, Ds_evs, ckpt_name="contextpred", seed=seed
        )

    if want("ft_gin_mask_fused"):
        out["ft_gin_mask_fused"] = _train_predict_gin_fused(
            gin_graphs_all, tr_idx, y_tr, eval_idxs, Ds_tr, Ds_evs, ckpt_name="masking", seed=seed + 53
        )

    return out
