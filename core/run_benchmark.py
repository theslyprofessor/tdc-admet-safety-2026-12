"""Unified strict Harness^2 zero-leakage runner for Harvard TDC ADMET binary benchmarks.

Usage:
    python core/run_benchmark.py --bench dili --stage featurize
    python core/run_benchmark.py --bench dili --stage cv
    python core/run_benchmark.py --bench dili --stage select
    python core/run_benchmark.py --bench dili --stage final

Benchmarks supported:
    dili    -> TDC.DILI (N=475, AUROC, Scaffold)
    pgp     -> TDC.Pgp_Broccatelli (N=1,212, AUROC, Scaffold)
    bbb     -> TDC.BBB_Martins (N=1,975, AUROC, Scaffold)
    cyp3a4s -> TDC.CYP3A4_Substrate_CarbonMangels (N=667, AUROC, Scaffold)
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from tdc.benchmark_group import admet_group

CORE_DIR = Path(__file__).resolve().parent
SUITE_DIR = CORE_DIR.parent
HERG_DIR = SUITE_DIR.parent / "tdc-herg"
WEIGHTS_DIR = HERG_DIR / "weights"

if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))
if str(HERG_DIR) not in sys.path:
    sys.path.append(str(HERG_DIR))

from cv_utils import build_fp_kernel_matrix, make_scaffold_cv_splits
from featurize import (
    compute_pretrained_embeddings,
    compute_rdkit_blocks,
    extract_gnn_embeddings,
)
from gnn_backbones import CheMeleonDMPNN, smiles_to_gin_graph
from models import (
    ALL_MODEL_NAMES,
    CHEMELEON_FT_MODELS,
    FP_KERNEL_MODELS,
    GIN_FT_MODELS,
    assemble_views,
    extract_chemeleon_atom_vm,
    fit_predict_all,
)

BENCH_MAP = {
    "dili": {"tdc_name": "DILI", "display": "TDC.DILI", "metric": "roc-auc", "n_repeats": 2},
    "pgp": {"tdc_name": "Pgp_Broccatelli", "display": "TDC.Pgp_Broccatelli", "metric": "roc-auc", "n_repeats": 2},
    "bbb": {"tdc_name": "BBB_Martins", "display": "TDC.BBB_Martins", "metric": "roc-auc", "n_repeats": 2},
    "cyp3a4s": {
        "tdc_name": "CYP3A4_Substrate_CarbonMangels",
        "display": "TDC.CYP3A4_Substrate_CarbonMangels",
        "metric": "roc-auc",
        "n_repeats": 2,
    },
    "hia": {"tdc_name": "HIA_Hou", "display": "TDC.HIA_Hou", "metric": "roc-auc", "n_repeats": 2},
    "bioav": {"tdc_name": "Bioavailability_Ma", "display": "TDC.Bioavailability_Ma", "metric": "roc-auc", "n_repeats": 2},
    "cyp2c9s": {
        "tdc_name": "CYP2C9_Substrate_CarbonMangels",
        "display": "TDC.CYP2C9_Substrate_CarbonMangels",
        "metric": "pr-auc",
        "n_repeats": 2,
    },
    "cyp2d6s": {
        "tdc_name": "CYP2D6_Substrate_CarbonMangels",
        "display": "TDC.CYP2D6_Substrate_CarbonMangels",
        "metric": "pr-auc",
        "n_repeats": 2,
    },
    "cyp2c9i": {
        "tdc_name": "CYP2C9_Veith",
        "display": "TDC.CYP2C9_Veith",
        "metric": "pr-auc",
        "n_repeats": 1,
    },
    "cyp2d6i": {
        "tdc_name": "CYP2D6_Veith",
        "display": "TDC.CYP2D6_Veith",
        "metric": "pr-auc",
        "n_repeats": 1,
    },
    "cyp3a4i": {
        "tdc_name": "CYP3A4_Veith",
        "display": "TDC.CYP3A4_Veith",
        "metric": "pr-auc",
        "n_repeats": 1,
    },
}

SEEDS = [1, 2, 3, 4, 5]


def _score_fn(metric: str):
    if metric == "pr-auc":
        return average_precision_score
    return roc_auc_score


def _metric_label(metric: str) -> str:
    return "AUPRC" if metric == "pr-auc" else "AUROC"


def _blend_transform(p: np.ndarray, mode: str) -> np.ndarray:
    if mode == "prob":
        return np.asarray(p, dtype=np.float64)
    if mode == "rank":
        return rankdata(p) / len(p)
    z = logit(np.clip(p, 1e-5, 1.0 - 1e-5))
    return (z - z.mean()) / (z.std() + 1e-9)


def stage_featurize(bench: str, bdir: Path):
    cfg = BENCH_MAP[bench]
    t0 = time.time()
    group = admet_group(path=str(SUITE_DIR / "data"))
    tv = group.get(cfg["tdc_name"])["train_val"].reset_index(drop=True)
    # STRICT ZERO TEST PEEKING: ONLY featurize unique SMILES in train_val!
    uniq_s = list(dict.fromkeys(list(tv["Drug"])))
    print(f"[{cfg['display']}] Featurizing {len(uniq_s)} unique train_val SMILES ONLY (ZERO test access)...", flush=True)

    t1 = time.time()
    rd = compute_rdkit_blocks(uniq_s, domain=bench, workers=8)
    neut_s = list(rd.pop("_neutral_smiles"))
    print(f"  RDKit + {bench}_alerts ({rd['domain_alerts'].shape}) + FPs done in {time.time() - t1:.1f}s", flush=True)

    t2 = time.time()
    seq = compute_pretrained_embeddings(neut_s, batch_size=64)
    print(f"  Pretrained seq embeddings done in {time.time() - t2:.1f}s", flush=True)

    tv_cache = {**rd, **seq, "_smiles": np.array(uniq_s, dtype=object), "_neutral_smiles": np.array(neut_s, dtype=object)}
    np.savez(bdir / "cache_tv.npz", **tv_cache)

    t3 = time.time()
    gnn = extract_gnn_embeddings(uniq_s, neut_s, batch_size=128)
    np.savez(bdir / "cache_tv_gnn.npz", **gnn)
    print(f"[{cfg['display']}] Saved cache_tv.npz & cache_tv_gnn.npz in {time.time() - t0:.1f}s total.", flush=True)


def stage_cv(bench: str, bdir: Path):
    torch.set_num_threads(8)
    cfg = BENCH_MAP[bench]
    n_repeats = cfg["n_repeats"]
    score_fn = _score_fn(cfg["metric"])
    mlabel = _metric_label(cfg["metric"])
    t0 = time.time()

    group = admet_group(path=str(SUITE_DIR / "data"))
    tv = group.get(cfg["tdc_name"])["train_val"].reset_index(drop=True)
    smiles = list(tv["Drug"])
    y = tv["Y"].to_numpy(dtype=np.int64)
    n = len(y)

    c_tv = np.load(bdir / "cache_tv.npz", allow_pickle=True)
    c_gnn = np.load(bdir / "cache_tv_gnn.npz")
    uniq_s = list(c_tv["_smiles"])
    s2i = {s: i for i, s in enumerate(uniq_s)}
    row_to_u = np.array([s2i[s] for s in smiles], dtype=np.int64)

    blocks = {k: c_tv[k][row_to_u].astype(np.float32) for k in c_tv.files if not k.startswith("_")}
    gnn = {k: c_gnn[k][row_to_u].astype(np.float32) for k in c_gnn.files}

    print(f"[{cfg['display']}] Computing FP kernel matrix ({n}x{n})...", flush=True)
    tk = time.time()
    K_fp = build_fp_kernel_matrix(blocks, np.arange(n, dtype=np.int64))
    print(f"  FP kernel done in {time.time() - tk:.1f}s", flush=True)

    views = assemble_views(blocks, gnn)
    rdkit_fp = blocks["rdkit_fp"]

    print(f"[{cfg['display']}] Precomputing CheMeleon [V, M] & GIN graphs on train_val ONLY...", flush=True)
    tp = time.time()
    vm_uniq = extract_chemeleon_atom_vm(uniq_s)
    vm_all = [vm_uniq[u] for u in row_to_u]
    cm_ref = CheMeleonDMPNN.from_checkpoint(WEIGHTS_DIR / "chemeleon" / "chemeleon_mp.pt", dropout=0.0)
    wo_w = cm_ref.W_o.weight.detach().clone()
    wo_b = cm_ref.W_o.bias.detach().clone()
    del cm_ref
    gin_uniq = [smiles_to_gin_graph(s) for s in uniq_s]
    gin_graphs_all = [gin_uniq[u] for u in row_to_u]
    print(f"  Graph precomputation done in {time.time() - tp:.1f}s", flush=True)

    repeats = make_scaffold_cv_splits(smiles, n_splits=5, n_repeats=n_repeats, base_seed=42)
    oofs = {m: np.zeros((n_repeats, n), dtype=np.float64) for m in ALL_MODEL_NAMES}

    for rep_i, folds in enumerate(repeats):
        for fold_i, (tr_idx, va_idx) in enumerate(folds):
            tf = time.time()
            seed = 100 * rep_i + 10 * fold_i + 7
            preds = fit_predict_all(
                tr_idx=tr_idx,
                y_tr=y[tr_idx],
                eval_idxs=[va_idx],
                views_all=views,
                rdkit_fp=rdkit_fp,
                K_fp_full=K_fp,
                vm_all=vm_all,
                wo_w=wo_w,
                wo_b=wo_b,
                gin_graphs_all=gin_graphs_all,
                seed=seed,
            )
            for m, plist in preds.items():
                oofs[m][rep_i, va_idx] = plist[0]
            top_f = max((score_fn(y[va_idx], plist[0]), m) for m, plist in preds.items())
            print(
                f"  rep {rep_i+1}/{n_repeats} fold {fold_i+1}/5 ({time.time()-tf:.1f}s): "
                f"best={top_f[1]} ({mlabel}={top_f[0]:.4f})",
                flush=True,
            )

    np.savez(bdir / "cv_oof.npz", y=y, **oofs)
    print(f"\n[{cfg['display']}] {n_repeats}x5-fold Murcko-scaffold CV {mlabel} summary (elapsed {time.time()-t0:.1f}s):", flush=True)
    summary = []
    for m in ALL_MODEL_NAMES:
        fold_aucs = []
        for rep_i, folds in enumerate(repeats):
            for _, va_idx in folds:
                fold_aucs.append(float(score_fn(y[va_idx], oofs[m][rep_i, va_idx])))
        summary.append((float(np.mean(fold_aucs)), float(np.std(fold_aucs)), m))
    for mean_a, std_a, m in sorted(summary, reverse=True):
        print(f"  {m:22s}: fold_mean={mean_a:.5f} +/- {std_a:.5f}", flush=True)


def _greedy_select_folds(
    oofs_t: dict[str, np.ndarray],
    y: np.ndarray,
    rep_fold_vas: list[tuple[int, np.ndarray]],
    score_fn=roc_auc_score,
    max_steps: int = 20,
    tol: float = 2e-5,
) -> tuple[dict[str, float], float]:
    names = sorted(oofs_t.keys())
    counts = {k: 0 for k in names}
    cur_sums = [np.zeros(len(va), dtype=np.float64) for _, va in rep_fold_vas]
    best_score = -1.0

    for step in range(1, max_steps + 1):
        best_k = None
        best_s = best_score
        for k in names:
            aucs = [
                score_fn(y[va], (cur_sums[fi] + oofs_t[k][rep_i, va]) / step)
                for fi, (rep_i, va) in enumerate(rep_fold_vas)
            ]
            sc = float(np.mean(aucs))
            if sc > best_s + tol:
                best_s = sc
                best_k = k
        if best_k is None:
            break
        counts[best_k] += 1
        for fi, (rep_i, va) in enumerate(rep_fold_vas):
            cur_sums[fi] += oofs_t[best_k][rep_i, va]
        best_score = best_s

    tot = sum(counts.values())
    weights = {k: v / tot for k, v in counts.items() if v > 0}
    return weights, best_score


MODEL_FAMILIES = {
    "svc_hybrid": ["svc_hybrid_c5", "svc_hybrid_all", "svc_hybrid_lap"],
    "svc_view": ["svc_ruzicka_fp", "svc_chemeleon", "svc_gin", "svc_seq_emb", "svc_desc_lap"],
    "bagged": ["et_maplight_gnn", "et_maplight_big", "rf_maplight_gnn"],
    "gbdt": ["cb_maplight_gnn", "cb_multi_all", "lgbm_maplight_gnn", "lgbm_multi_gnn", "xgb_multi_gnn"],
    "gnn_nn": ["ft_chemeleon_reg", "ft_gin_ctx_fused", "ft_gin_mask_fused", "res_mlp_all"],
    "linear": ["logreg_multimodal", "logreg_gnn_seq"],
}


def _family_top1_select(
    oofs_t: dict[str, np.ndarray],
    y: np.ndarray,
    rep_fold_vas: list[tuple[int, np.ndarray]],
    score_fn=roc_auc_score,
    k_fam: int = 5,
) -> tuple[dict[str, float], float]:
    fam_best = []
    for _, members in MODEL_FAMILIES.items():
        avail = [m for m in members if m in oofs_t]
        if not avail:
            continue
        best_m, best_s = None, -1.0
        for m in avail:
            sc = float(np.mean([score_fn(y[va], oofs_t[m][r, va]) for r, va in rep_fold_vas]))
            if sc > best_s:
                best_s, best_m = sc, m
        fam_best.append((best_s, best_m))
    fam_best.sort(reverse=True)
    chosen = [m for _, m in fam_best[:k_fam]]
    w = {m: 1.0 / len(chosen) for m in chosen}
    aucs = [
        score_fn(y[va], sum(w[m] * oofs_t[m][r, va] for m in chosen))
        for r, va in rep_fold_vas
    ]
    return w, float(np.mean(aucs))


def stage_select(bench: str, bdir: Path):
    cfg = BENCH_MAP[bench]
    n_repeats = cfg["n_repeats"]
    score_fn = _score_fn(cfg["metric"])
    mlabel = _metric_label(cfg["metric"])

    group = admet_group(path=str(SUITE_DIR / "data"))
    tv = group.get(cfg["tdc_name"])["train_val"].reset_index(drop=True)
    smiles = list(tv["Drug"])
    repeats = make_scaffold_cv_splits(smiles, n_splits=5, n_repeats=n_repeats, base_seed=42)
    rep_fold_vas = [(rep_i, va) for rep_i, folds in enumerate(repeats) for _, va in folds]

    d = np.load(bdir / "cv_oof.npz")
    y = d["y"]
    oofs = {k: d[k] for k in d.files if k != "y"}
    n = len(y)

    per_member = {}
    for k, arr in oofs.items():
        fold_aucs = [float(score_fn(y[va], arr[rep_i, va])) for rep_i, va in rep_fold_vas]
        per_member[k] = {
            "fold_mean": round(float(np.mean(fold_aucs)), 5),
            "fold_std": round(float(np.std(fold_aucs)), 5),
        }

    print(f"[{cfg['display']}] Loaded {len(oofs)} models on {n_repeats}x5-fold Murcko-scaffold CV {mlabel} ({n} train_val):")
    for k, st in sorted(per_member.items(), key=lambda kv: -kv[1]["fold_mean"]):
        print(f"  {k:22s}: fold_mean={st['fold_mean']:.5f} +/- {st['fold_std']:.5f}")

    results = {}
    for mode in ("rank", "zlogit", "prob"):
        oofs_t = {}
        for k, arr in oofs.items():
            norm = np.zeros_like(arr, dtype=np.float64)
            for rep_i, va in rep_fold_vas:
                norm[rep_i, va] = _blend_transform(arr[rep_i, va], mode)
            oofs_t[k] = norm

        for strat_name, sel_fn in [
            (f"greedy_{mode}", lambda vas: _greedy_select_folds(oofs_t, y, vas, score_fn=score_fn, max_steps=20, tol=2e-5)),
            (f"family5_{mode}", lambda vas: _family_top1_select(oofs_t, y, vas, score_fn=score_fn, k_fam=5)),
        ]:
            w_full, sc_full = sel_fn(rep_fold_vas)
            nested_aucs = []
            for rep_i, folds in enumerate(repeats):
                for hold_fi in range(len(folds)):
                    inner_vas = [(rep_i, va) for fi, (_, va) in enumerate(folds) if fi != hold_fi]
                    w_sub, _ = sel_fn(inner_vas)
                    va = folds[hold_fi][1]
                    pred_va = sum(w * oofs_t[k][rep_i, va] for k, w in w_sub.items())
                    nested_aucs.append(float(score_fn(y[va], pred_va)))

            nested_mean = float(np.mean(nested_aucs))
            nested_std = float(np.std(nested_aucs))
            print(f"\n  [{strat_name}] full_fold_mean={sc_full:.5f}  nested_fold_mean={nested_mean:.5f} +/- {nested_std:.5f}")
            for k, w in sorted(w_full.items(), key=lambda kv: -kv[1]):
                print(f"    {k:22s}: {w:.4f}")

            results[strat_name] = {
                "blend_mode": mode,
                "weights": w_full,
                "full_fold_mean": round(sc_full, 5),
                "nested_fold_mean": round(nested_mean, 5),
                "nested_fold_std": round(nested_std, 5),
                "nested_per_fold": [round(x, 5) for x in nested_aucs],
            }

    best_key = max(results.keys(), key=lambda m: (results[m]["nested_fold_mean"], results[m]["full_fold_mean"]))
    best = results[best_key]
    out = {
        "benchmark": cfg["display"],
        "metric": mlabel,
        "tdc_metric": cfg["metric"],
        "strategy": best_key,
        "blend_mode": best["blend_mode"],
        "greedy_weights": best["weights"],
        "cv_full_fold_mean": best["full_fold_mean"],
        "cv_nested_fold_mean": best["nested_fold_mean"],
        "cv_nested_fold_std": best["nested_fold_std"],
        "cv_nested_per_fold": best["nested_per_fold"],
        "all_modes": results,
        "num_candidates": len(oofs),
        "per_member_cv": dict(sorted(per_member.items(), key=lambda kv: -kv[1]["fold_mean"])),
    }
    (bdir / "weights.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"\n[{cfg['display']}] LOCKED strategy={best_key}, blend_mode={best['blend_mode']}, "
        f"nested_fold_mean={best['nested_fold_mean']:.5f} +/- {best['nested_fold_std']:.5f}, "
        f"full_fold_mean={best['full_fold_mean']:.5f} -> {bdir / 'weights.json'}",
        flush=True,
    )


def _load_or_build_all_features(bench: str, bdir: Path, te_smiles: list[str]):
    c_tv = np.load(bdir / "cache_tv.npz", allow_pickle=True)
    c_gnn_tv = np.load(bdir / "cache_tv_gnn.npz")

    tv_uniq = list(c_tv["_smiles"])
    tv_set = set(tv_uniq)
    new_te_uniq = [s for s in dict.fromkeys(te_smiles) if s not in tv_set]
    print(f"  Reusing {len(tv_uniq)} cached train_val SMILES; featurizing {len(new_te_uniq)} new test SMILES...", flush=True)

    cache_te_path = bdir / "cache_te_new.npz"
    cache_te_gnn_path = bdir / "cache_te_new_gnn.npz"
    if len(new_te_uniq) == 0:
        all_uniq = tv_uniq
        s2i = {s: i for i, s in enumerate(all_uniq)}
        blocks_u = {k: c_tv[k].astype(np.float32) for k in c_tv.files if not k.startswith("_")}
        gnn_u = {k: c_gnn_tv[k].astype(np.float32) for k in c_gnn_tv.files}
        return all_uniq, s2i, blocks_u, gnn_u

    if cache_te_path.exists() and cache_te_gnn_path.exists():
        c_te = np.load(cache_te_path, allow_pickle=True)
        c_gnn_te = np.load(cache_te_gnn_path)
    else:
        t0 = time.time()
        rd_te = compute_rdkit_blocks(new_te_uniq, domain=bench, workers=8)
        neut_te = list(rd_te.pop("_neutral_smiles"))
        seq_te = compute_pretrained_embeddings(neut_te, batch_size=64)
        te_dict = {**rd_te, **seq_te, "_smiles": np.array(new_te_uniq, dtype=object), "_neutral_smiles": np.array(neut_te, dtype=object)}
        np.savez(cache_te_path, **te_dict)
        gnn_te = extract_gnn_embeddings(new_te_uniq, neut_te, batch_size=128)
        np.savez(cache_te_gnn_path, **gnn_te)
        print(f"  Test deterministic featurization done in {time.time() - t0:.1f}s", flush=True)
        c_te = np.load(cache_te_path, allow_pickle=True)
        c_gnn_te = np.load(cache_te_gnn_path)

    all_uniq = tv_uniq + list(c_te["_smiles"])
    s2i = {s: i for i, s in enumerate(all_uniq)}
    blocks_u = {k: np.vstack([c_tv[k], c_te[k]]).astype(np.float32) for k in c_tv.files if not k.startswith("_")}
    gnn_u = {k: np.vstack([c_gnn_tv[k], c_gnn_te[k]]).astype(np.float32) for k in c_gnn_tv.files}
    return all_uniq, s2i, blocks_u, gnn_u


def stage_final(bench: str, bdir: Path):
    torch.set_num_threads(8)
    t0 = time.time()
    bcfg = BENCH_MAP[bench]
    score_fn = _score_fn(bcfg["metric"])
    mlabel = _metric_label(bcfg["metric"])
    mkey = mlabel.lower()

    wcfg = json.loads((bdir / "weights.json").read_text())
    W: dict[str, float] = wcfg["greedy_weights"]
    blend_mode: str = wcfg["blend_mode"]
    active = set(W.keys())
    print(f"[{bcfg['display']}] Loaded locked weights.json: blend_mode={blend_mode}, members={W}", flush=True)

    group = admet_group(path=str(SUITE_DIR / "data"))
    b = group.get(bcfg["tdc_name"])
    tv = b["train_val"].reset_index(drop=True)
    te = b["test"].reset_index(drop=True)
    name = b["name"]

    tv_smiles = list(tv["Drug"])
    te_smiles = list(te["Drug"])
    y_tr = tv["Y"].to_numpy(dtype=np.int64)
    y_te = te["Y"].to_numpy(dtype=np.int64)

    all_uniq, s2i, blocks_u, gnn_u = _load_or_build_all_features(bench, bdir, te_smiles)
    all_rows_smiles = tv_smiles + te_smiles
    row_to_u = np.array([s2i[s] for s in all_rows_smiles], dtype=np.int64)
    blocks = {k: v[row_to_u] for k, v in blocks_u.items()}
    gnn = {k: v[row_to_u] for k, v in gnn_u.items()}

    n_tv = len(tv_smiles)
    n_te = len(te_smiles)
    tv_idx = np.arange(n_tv, dtype=np.int64)
    te_idx = np.arange(n_tv, n_tv + n_te, dtype=np.int64)

    K_fp_all_tv = None
    if active & FP_KERNEL_MODELS:
        tk = time.time()
        all_idx = np.arange(n_tv + n_te, dtype=np.int64)
        K_fp_all_tv = build_fp_kernel_matrix(blocks, all_idx, tv_idx)
        print(f"  FP kernel {K_fp_all_tv.shape} computed in {time.time() - tk:.1f}s", flush=True)

    views = assemble_views(blocks, gnn)
    rdkit_fp = blocks["rdkit_fp"]

    vm_all, wo_w, wo_b = None, None, None
    gin_graphs_all = None
    if active & CHEMELEON_FT_MODELS:
        vm_uniq = extract_chemeleon_atom_vm(all_uniq)
        vm_all = [vm_uniq[u] for u in row_to_u]
        cm_ref = CheMeleonDMPNN.from_checkpoint(WEIGHTS_DIR / "chemeleon" / "chemeleon_mp.pt", dropout=0.0)
        wo_w = cm_ref.W_o.weight.detach().clone()
        wo_b = cm_ref.W_o.bias.detach().clone()
        del cm_ref
    if active & GIN_FT_MODELS:
        gin_uniq = [smiles_to_gin_graph(s) for s in all_uniq]
        gin_graphs_all = [gin_uniq[u] for u in row_to_u]

    def _run_one_seed(y_fit: np.ndarray, seed: int) -> dict[str, np.ndarray]:
        preds = fit_predict_all(
            tr_idx=tv_idx,
            y_tr=y_fit,
            eval_idxs=[te_idx],
            views_all=views,
            rdkit_fp=rdkit_fp,
            K_fp_full=K_fp_all_tv,
            vm_all=vm_all,
            wo_w=wo_w,
            wo_b=wo_b,
            gin_graphs_all=gin_graphs_all,
            seed=seed,
            active_models=active,
        )
        return {k: v[0] for k, v in preds.items()}

    print(f"\n=== Official 5-Seed {bcfg['display']} Test Evaluation (Locked Ensemble) ===", flush=True)
    member_preds = {k: [] for k in W}
    ens_preds = []
    for seed in SEEDS:
        ts = time.time()
        allp = _run_one_seed(y_tr, seed=seed)
        for k in W:
            member_preds[k].append({name: allp[k]})
        ens_pred = sum(w * _blend_transform(allp[k], blend_mode) for k, w in W.items())
        ens_preds.append({name: ens_pred})
        per_m = " ".join(f"{k}={score_fn(y_te, allp[k]):.4f}" for k in sorted(W))
        print(f"  seed {seed} ({time.time() - ts:.1f}s): ENS {mlabel}={score_fn(y_te, ens_pred):.5f} | {per_m}", flush=True)

    ens_eval = [float(x) for x in group.evaluate_many(ens_preds)[name]]
    member_eval = {k: [float(x) for x in group.evaluate_many(v)[name]] for k, v in member_preds.items()}

    print(f"\n=== Planted Label-Permutation Negative Control (5 seeds) ===", flush=True)
    neg_preds = []
    for seed in SEEDS:
        ts = time.time()
        rng = np.random.default_rng(9000 + seed)
        y_perm = rng.permutation(y_tr)
        allp = _run_one_seed(y_perm, seed=seed)
        ens_pred = sum(w * _blend_transform(allp[k], blend_mode) for k, w in W.items())
        neg_preds.append({name: ens_pred})
        print(f"  perm seed {seed} ({time.time() - ts:.1f}s): perm ENS {mlabel} = {score_fn(y_te, ens_pred):.5f}", flush=True)

    neg_eval = [float(x) for x in group.evaluate_many(neg_preds)[name]]

    # Append-only run counter in final_runs.log (NEVER overwrite!)
    log_path = bdir / "final_runs.log"
    run_num = 1
    if log_path.exists():
        run_num = len([ln for ln in log_path.read_text().splitlines() if ln.strip()]) + 1

    ts_iso = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with log_path.open("a") as f:
        f.write(
            f"run={run_num} ts={ts_iso} metric={mlabel} blend={blend_mode} "
            f"test_{mkey}={ens_eval[0]:.5f}+/-{ens_eval[1]:.5f} "
            f"neg_ctrl={neg_eval[0]:.5f}+/-{neg_eval[1]:.5f}\n"
        )

    res = {
        "run_number": run_num,
        "timestamp_utc": ts_iso,
        "benchmark": bcfg["display"],
        "metric": mlabel,
        "tdc_metric": bcfg["metric"],
        "n_train_val": n_tv,
        "n_test": n_te,
        "test_pos_rate": round(float(y_te.mean()), 5),
        "strategy": wcfg.get("strategy"),
        "blend_mode": blend_mode,
        "weights": W,
        "cv_nested_fold_mean": wcfg.get("cv_nested_fold_mean"),
        "cv_nested_fold_std": wcfg.get("cv_nested_fold_std"),
        "cv_full_fold_mean": wcfg.get("cv_full_fold_mean"),
        "official_5seed_test_score": ens_eval,
        f"official_5seed_test_{mkey}": ens_eval,
        "official_5seed_members": member_eval,
        "planted_label_permutation_neg_ctrl": neg_eval,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = bdir / f"results_{bench}_run{run_num}.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n")

    print(f"\n================ FINAL {bcfg['display']} RESULT ================", flush=True)
    print(f"  Official 5-seed Test {mlabel} : {ens_eval[0]:.4f} +/- {ens_eval[1]:.4f}", flush=True)
    print(f"  Planted Neg-Control {mlabel}  : {neg_eval[0]:.4f} +/- {neg_eval[1]:.4f}", flush=True)
    print(f"  Final Run Count               : {run_num} (logged to {log_path})", flush=True)
    print(f"  Saved                         : {out_json}", flush=True)

    # Free disk space immediately after locked final results are persisted
    removed = 0
    for pat in ("cache_*.npz", "cache_*.npy"):
        for p in bdir.glob(pat):
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
    if removed:
        print(f"  Cleaned {removed} cache file(s) from {bdir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=sorted(BENCH_MAP.keys()))
    ap.add_argument("--stage", required=True, choices=["featurize", "cv", "select", "final"])
    args = ap.parse_args()

    bdir = SUITE_DIR / args.bench
    bdir.mkdir(parents=True, exist_ok=True)

    if args.stage == "featurize":
        stage_featurize(args.bench, bdir)
    elif args.stage == "cv":
        stage_cv(args.bench, bdir)
    elif args.stage == "select":
        stage_select(args.bench, bdir)
    elif args.stage == "final":
        stage_final(args.bench, bdir)


if __name__ == "__main__":
    main()
