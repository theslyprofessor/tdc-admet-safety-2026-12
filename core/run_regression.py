"""Unified strict Harness^2 zero-leakage runner for Harvard TDC ADMET regression benchmarks.

Usage:
    python core/run_regression.py --bench caco2 --stage featurize
    python core/run_regression.py --bench caco2 --stage cv
    python core/run_regression.py --bench caco2 --stage select
    python core/run_regression.py --bench caco2 --stage final
    python core/run_regression.py --bench caco2 --stage all

Benchmarks supported (all 9 regression tasks in tdc.benchmark_group.admet_group):
    caco2      -> TDC.Caco2_Wang (MAE, Scaffold)
    lipo       -> TDC.Lipophilicity_AstraZeneca (MAE, Scaffold)
    solubility -> TDC.Solubility_AqSolDB (MAE, Scaffold)
    ppbr       -> TDC.PPBR_AZ (MAE, Scaffold)
    vdss       -> TDC.VDss_Lombardo (Spearman, Scaffold)
    half_life  -> TDC.Half_Life_Obach (Spearman, Scaffold)
    cl_hep     -> TDC.Clearance_Hepatocyte_AZ (Spearman, Scaffold)
    cl_mic     -> TDC.Clearance_Microsome_AZ (Spearman, Scaffold)
    ld50       -> TDC.LD50_Zhu (MAE, Scaffold)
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
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import mean_absolute_error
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
from models import assemble_views, extract_chemeleon_atom_vm
from models_reg import (
    ALL_REG_MODEL_NAMES,
    CHEMELEON_FT_REG_MODELS,
    FP_KERNEL_REG_MODELS,
    GIN_FT_REG_MODELS,
    REG_MODEL_FAMILIES,
    fit_predict_all_reg,
)

BENCH_MAP = {
    "caco2": {
        "tdc_name": "Caco2_Wang",
        "display": "TDC.Caco2_Wang",
        "metric": "mae",
        "transforms": ["raw"],
        "clip": None,
        "n_repeats": 1,
    },
    "lipo": {
        "tdc_name": "Lipophilicity_AstraZeneca",
        "display": "TDC.Lipophilicity_AstraZeneca",
        "metric": "mae",
        "transforms": ["raw"],
        "clip": None,
        "n_repeats": 1,
    },
    "solubility": {
        "tdc_name": "Solubility_AqSolDB",
        "display": "TDC.Solubility_AqSolDB",
        "metric": "mae",
        "transforms": ["raw"],
        "clip": None,
        "n_repeats": 1,
    },
    "ppbr": {
        "tdc_name": "PPBR_AZ",
        "display": "TDC.PPBR_AZ",
        "metric": "mae",
        "transforms": ["raw", "log1p_inv100"],
        "clip": (0.0, 100.0),
        "n_repeats": 1,
    },
    "vdss": {
        "tdc_name": "VDss_Lombardo",
        "display": "TDC.VDss_Lombardo",
        "metric": "spearman",
        "transforms": ["raw", "log1p"],
        "clip": None,
        "n_repeats": 1,
    },
    "half_life": {
        "tdc_name": "Half_Life_Obach",
        "display": "TDC.Half_Life_Obach",
        "metric": "spearman",
        "transforms": ["raw", "log1p"],
        "clip": None,
        "n_repeats": 2,
    },
    "cl_hep": {
        "tdc_name": "Clearance_Hepatocyte_AZ",
        "display": "TDC.Clearance_Hepatocyte_AZ",
        "metric": "spearman",
        "transforms": ["raw", "log1p"],
        "clip": None,
        "n_repeats": 1,
    },
    "cl_mic": {
        "tdc_name": "Clearance_Microsome_AZ",
        "display": "TDC.Clearance_Microsome_AZ",
        "metric": "spearman",
        "transforms": ["raw", "log1p"],
        "clip": None,
        "n_repeats": 1,
    },
    "ld50": {
        "tdc_name": "LD50_Zhu",
        "display": "TDC.LD50_Zhu",
        "metric": "mae",
        "transforms": ["raw"],
        "clip": None,
        "n_repeats": 1,
    },
}

SEEDS = [1, 2, 3, 4, 5]


def _fwd_transform(y: np.ndarray, tname: str) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if tname == "raw":
        return y.copy()
    if tname == "log1p":
        return np.log1p(np.maximum(y, 0.0))
    if tname == "log1p_inv100":
        return np.log1p(np.maximum(100.0 - y, 0.0))
    raise ValueError(f"Unknown transform: {tname}")


def _inv_transform(p: np.ndarray, tname: str, clip: tuple[float, float] | None) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if tname == "raw":
        out = p.copy()
    elif tname == "log1p":
        out = np.expm1(np.clip(p, -5.0, 20.0))
    elif tname == "log1p_inv100":
        out = 100.0 - np.expm1(np.clip(p, -5.0, 10.0))
    else:
        raise ValueError(f"Unknown transform: {tname}")
    if clip is not None:
        out = np.clip(out, clip[0], clip[1])
    return out


def _eval_metric(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    if metric == "mae":
        return float(mean_absolute_error(y_true, y_pred))
    if metric == "spearman":
        r = spearmanr(y_true, y_pred).statistic
        return 0.0 if (r is None or not np.isfinite(r)) else float(r)
    raise ValueError(f"Unknown metric: {metric}")


def _utility(score: float, metric: str) -> float:
    """Higher-is-better utility for model selection."""
    return -score if metric == "mae" else score


def _blend_preds(
    pred_map: dict[str, np.ndarray],
    weights: dict[str, float],
    blend_mode: str,
    clip: tuple[float, float] | None = None,
) -> np.ndarray:
    keys = list(weights.keys())
    if blend_mode == "mean":
        out = sum(weights[k] * pred_map[k] for k in keys)
    elif blend_mode == "median":
        out = np.median(np.vstack([pred_map[k] for k in keys]), axis=0)
    elif blend_mode == "rank":
        out = sum(weights[k] * (rankdata(pred_map[k]) / len(pred_map[k])) for k in keys)
    elif blend_mode == "zscore":
        parts = []
        for k in keys:
            p = pred_map[k]
            z = (p - p.mean()) / (p.std() + 1e-9)
            parts.append(weights[k] * z)
        out = sum(parts)
    else:
        raise ValueError(f"Unknown blend_mode: {blend_mode}")
    if clip is not None and blend_mode in ("mean", "median"):
        out = np.clip(out, clip[0], clip[1])
    return np.asarray(out, dtype=np.float64)


def stage_featurize(bench: str, bdir: Path):
    cfg = BENCH_MAP[bench]
    t0 = time.time()
    group = admet_group(path=str(SUITE_DIR / "data"))
    tv = group.get(cfg["tdc_name"])["train_val"].reset_index(drop=True)
    # STRICT ZERO TEST PEEKING: ONLY featurize unique SMILES in train_val!
    uniq_s = list(dict.fromkeys(list(tv["Drug"])))
    print(f"[{cfg['display']}] Featurizing {len(uniq_s)} unique train_val SMILES ONLY (ZERO test access)...", flush=True)

    t1 = time.time()
    rd = compute_rdkit_blocks(uniq_s, domain="admet_reg", workers=8)
    neut_s = list(rd.pop("_neutral_smiles"))
    print(f"  RDKit + admet_reg alerts ({rd['domain_alerts'].shape}) + FPs done in {time.time() - t1:.1f}s", flush=True)

    t2 = time.time()
    seq = compute_pretrained_embeddings(neut_s, batch_size=64)
    print(f"  Pretrained seq embeddings done in {time.time() - t2:.1f}s", flush=True)

    tv_cache = {**rd, **seq, "_smiles": np.array(uniq_s, dtype=object), "_neutral_smiles": np.array(neut_s, dtype=object)}
    np.savez_compressed(bdir / "cache_tv.npz", **tv_cache)

    gnn = extract_gnn_embeddings(uniq_s, neut_s, batch_size=128)
    np.savez_compressed(bdir / "cache_tv_gnn.npz", **gnn)
    print(f"[{cfg['display']}] Saved cache_tv.npz & cache_tv_gnn.npz in {time.time() - t0:.1f}s total.", flush=True)


def stage_cv(bench: str, bdir: Path):
    torch.set_num_threads(8)
    cfg = BENCH_MAP[bench]
    n_repeats = cfg["n_repeats"]
    metric = cfg["metric"]
    clip = cfg["clip"]
    t0 = time.time()

    group = admet_group(path=str(SUITE_DIR / "data"))
    tv = group.get(cfg["tdc_name"])["train_val"].reset_index(drop=True)
    smiles = list(tv["Drug"])
    y_raw = tv["Y"].to_numpy(dtype=np.float64)
    n = len(y_raw)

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

    for tname in cfg["transforms"]:
        print(f"\n[{cfg['display']}] Running {n_repeats}x5-fold Murcko-scaffold CV (transform={tname}, metric={metric})...", flush=True)
        y_work = _fwd_transform(y_raw, tname)
        oofs = {m: np.zeros((n_repeats, n), dtype=np.float64) for m in ALL_REG_MODEL_NAMES}

        for rep_i, folds in enumerate(repeats):
            for fold_i, (tr_idx, va_idx) in enumerate(folds):
                tf = time.time()
                seed = 100 * rep_i + 10 * fold_i + 7
                preds = fit_predict_all_reg(
                    tr_idx=tr_idx,
                    y_tr=y_work[tr_idx],
                    eval_idxs=[va_idx],
                    views_all=views,
                    rdkit_fp=rdkit_fp,
                    K_fp_full=K_fp,
                    vm_all=vm_all,
                    wo_w=wo_w,
                    wo_b=wo_b,
                    gin_graphs_all=gin_graphs_all,
                    metric=metric,
                    seed=seed,
                )
                for m, plist in preds.items():
                    p_va = plist[0]
                    if metric == "mae":
                        p_va = _inv_transform(p_va, tname, clip)
                    oofs[m][rep_i, va_idx] = p_va

                scored = [
                    (_utility(_eval_metric(y_raw[va_idx], oofs[m][rep_i, va_idx], metric), metric),
                     _eval_metric(y_raw[va_idx], oofs[m][rep_i, va_idx], metric), m)
                    for m in preds
                ]
                top_f = max(scored)
                print(
                    f"  [{tname}] rep {rep_i+1}/{n_repeats} fold {fold_i+1}/5 ({time.time()-tf:.1f}s): "
                    f"best={top_f[2]} ({metric}={top_f[1]:.4f})",
                    flush=True,
                )

        np.savez(bdir / f"cv_oof_{tname}.npz", y=y_raw, **oofs)
        print(f"\n[{cfg['display']}] CV summary (transform={tname}, elapsed {time.time()-t0:.1f}s):", flush=True)
        summary = []
        for m in ALL_REG_MODEL_NAMES:
            fold_sc = [
                _eval_metric(y_raw[va_idx], oofs[m][rep_i, va_idx], metric)
                for rep_i, folds in enumerate(repeats)
                for _, va_idx in folds
            ]
            mean_s = float(np.mean(fold_sc))
            std_s = float(np.std(fold_sc))
            summary.append((_utility(mean_s, metric), mean_s, std_s, m))
        for _, mean_s, std_s, m in sorted(summary, reverse=True):
            print(f"  {m:22s}: fold_mean={mean_s:.5f} +/- {std_s:.5f}", flush=True)


def _greedy_select_folds_reg(
    oofs: dict[str, np.ndarray],
    y: np.ndarray,
    rep_fold_vas: list[tuple[int, np.ndarray]],
    metric: str,
    blend_mode: str,
    clip: tuple[float, float] | None,
    max_steps: int = 20,
    tol: float = 1e-5,
) -> tuple[dict[str, float], float]:
    names = sorted(oofs.keys())
    counts = {k: 0 for k in names}

    # Pre-transform per fold if rank/zscore
    oofs_t: dict[str, list[np.ndarray]] = {}
    for k in names:
        fl = []
        for r, va in rep_fold_vas:
            p = oofs[k][r, va]
            if blend_mode == "rank":
                fl.append(rankdata(p) / len(p))
            elif blend_mode == "zscore":
                fl.append((p - p.mean()) / (p.std() + 1e-9))
            else:
                fl.append(p)
        oofs_t[k] = fl

    cur_sums = [np.zeros(len(va), dtype=np.float64) for _, va in rep_fold_vas]
    best_util = -1e18
    best_score = 0.0

    for step in range(1, max_steps + 1):
        best_k = None
        best_u = best_util
        best_sc = best_score
        for k in names:
            scs = []
            for fi, (_, va) in enumerate(rep_fold_vas):
                cand = (cur_sums[fi] + oofs_t[k][fi]) / step
                if clip is not None and blend_mode == "mean":
                    cand = np.clip(cand, clip[0], clip[1])
                scs.append(_eval_metric(y[va], cand, metric))
            sc = float(np.mean(scs))
            u = _utility(sc, metric)
            if u > best_u + tol:
                best_u = u
                best_sc = sc
                best_k = k
        if best_k is None:
            break
        counts[best_k] += 1
        for fi in range(len(rep_fold_vas)):
            cur_sums[fi] += oofs_t[best_k][fi]
        best_util = best_u
        best_score = best_sc

    tot = sum(counts.values())
    weights = {k: v / tot for k, v in counts.items() if v > 0}
    return weights, best_score


def _family_top1_select_reg(
    oofs: dict[str, np.ndarray],
    y: np.ndarray,
    rep_fold_vas: list[tuple[int, np.ndarray]],
    metric: str,
    blend_mode: str,
    clip: tuple[float, float] | None,
    k_fam: int = 5,
) -> tuple[dict[str, float], float]:
    fam_best = []
    for _, members in REG_MODEL_FAMILIES.items():
        avail = [m for m in members if m in oofs]
        if not avail:
            continue
        best_m, best_u = None, -1e18
        for m in avail:
            sc = float(np.mean([_eval_metric(y[va], oofs[m][r, va], metric) for r, va in rep_fold_vas]))
            u = _utility(sc, metric)
            if u > best_u:
                best_u, best_m = u, m
        fam_best.append((best_u, best_m))
    fam_best.sort(reverse=True)
    chosen = [m for _, m in fam_best[:k_fam]]
    w = {m: 1.0 / len(chosen) for m in chosen}

    scs = []
    for r, va in rep_fold_vas:
        pmap = {m: oofs[m][r, va] for m in chosen}
        pred = _blend_preds(pmap, w, blend_mode, clip=clip)
        scs.append(_eval_metric(y[va], pred, metric))
    return w, float(np.mean(scs))


def stage_select(bench: str, bdir: Path):
    cfg = BENCH_MAP[bench]
    n_repeats = cfg["n_repeats"]
    metric = cfg["metric"]
    clip = cfg["clip"]

    group = admet_group(path=str(SUITE_DIR / "data"))
    tv = group.get(cfg["tdc_name"])["train_val"].reset_index(drop=True)
    smiles = list(tv["Drug"])
    repeats = make_scaffold_cv_splits(smiles, n_splits=5, n_repeats=n_repeats, base_seed=42)
    rep_fold_vas = [(rep_i, va) for rep_i, folds in enumerate(repeats) for _, va in folds]

    all_results = {}
    per_transform_members = {}

    for tname in cfg["transforms"]:
        d = np.load(bdir / f"cv_oof_{tname}.npz")
        y = d["y"]
        oofs = {k: d[k] for k in d.files if k != "y"}
        n = len(y)

        per_member = {}
        for k, arr in oofs.items():
            fold_scs = [_eval_metric(y[va], arr[rep_i, va], metric) for rep_i, va in rep_fold_vas]
            per_member[k] = {
                "fold_mean": round(float(np.mean(fold_scs)), 5),
                "fold_std": round(float(np.std(fold_scs)), 5),
            }
        per_transform_members[tname] = dict(
            sorted(per_member.items(), key=lambda kv: -_utility(kv[1]["fold_mean"], metric))
        )

        print(f"\n[{cfg['display']}] transform={tname} ({len(oofs)} models, {n_repeats}x5-fold CV, N={n}):")
        for k, st in list(per_transform_members[tname].items())[:10]:
            print(f"  {k:22s}: {metric}={st['fold_mean']:.5f} +/- {st['fold_std']:.5f}")

        if metric == "mae":
            strat_specs = [
                ("family5", "mean"),
                ("family5", "median"),
                ("greedy", "mean"),
            ]
        else:
            strat_specs = [
                ("family5", "rank"),
                ("family5", "zscore"),
                ("family5", "mean"),
                ("greedy", "rank"),
                ("greedy", "zscore"),
            ]

        for kind, bmode in strat_specs:
            strat_key = f"{tname}__{kind}_{bmode}"

            def _sel(vas, _kind=kind, _bmode=bmode):
                if _kind == "family5":
                    return _family_top1_select_reg(oofs, y, vas, metric, _bmode, clip, k_fam=5)
                return _greedy_select_folds_reg(oofs, y, vas, metric, _bmode, clip, max_steps=20, tol=1e-5)

            w_full, sc_full = _sel(rep_fold_vas)
            nested_scs = []
            for rep_i, folds in enumerate(repeats):
                for hold_fi in range(len(folds)):
                    inner_vas = [(rep_i, va) for fi, (_, va) in enumerate(folds) if fi != hold_fi]
                    w_sub, _ = _sel(inner_vas)
                    va = folds[hold_fi][1]
                    pmap = {k: oofs[k][rep_i, va] for k in w_sub}
                    pred_va = _blend_preds(pmap, w_sub, bmode, clip=clip)
                    nested_scs.append(_eval_metric(y[va], pred_va, metric))

            nested_mean = float(np.mean(nested_scs))
            nested_std = float(np.std(nested_scs))
            print(f"  [{strat_key:26s}] full={sc_full:.5f}  nested={nested_mean:.5f} +/- {nested_std:.5f}")
            for k, w in sorted(w_full.items(), key=lambda kv: -kv[1]):
                print(f"    {k:22s}: {w:.4f}")

            all_results[strat_key] = {
                "target_transform": tname,
                "blend_mode": bmode,
                "weights": w_full,
                "full_fold_mean": round(sc_full, 5),
                "nested_fold_mean": round(nested_mean, 5),
                "nested_fold_std": round(nested_std, 5),
                "nested_per_fold": [round(x, 5) for x in nested_scs],
            }

    best_key = max(
        all_results.keys(),
        key=lambda m: (
            _utility(all_results[m]["nested_fold_mean"], metric),
            _utility(all_results[m]["full_fold_mean"], metric),
        ),
    )
    best = all_results[best_key]
    out = {
        "benchmark": cfg["display"],
        "metric": metric,
        "strategy": best_key,
        "target_transform": best["target_transform"],
        "blend_mode": best["blend_mode"],
        "weights": best["weights"],
        "cv_full_fold_mean": best["full_fold_mean"],
        "cv_nested_fold_mean": best["nested_fold_mean"],
        "cv_nested_fold_std": best["nested_fold_std"],
        "cv_nested_per_fold": best["nested_per_fold"],
        "all_modes": all_results,
        "per_member_cv": per_transform_members[best["target_transform"]],
    }
    (bdir / "weights.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"\n[{cfg['display']}] LOCKED strategy={best_key}, transform={best['target_transform']}, "
        f"blend_mode={best['blend_mode']}, nested_{metric}={best['nested_fold_mean']:.5f} +/- "
        f"{best['nested_fold_std']:.5f} -> {bdir / 'weights.json'}",
        flush=True,
    )


def _load_or_build_all_features(bdir: Path, te_smiles: list[str]):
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
        rd_te = compute_rdkit_blocks(new_te_uniq, domain="admet_reg", workers=8)
        neut_te = list(rd_te.pop("_neutral_smiles"))
        seq_te = compute_pretrained_embeddings(neut_te, batch_size=64)
        te_dict = {**rd_te, **seq_te, "_smiles": np.array(new_te_uniq, dtype=object), "_neutral_smiles": np.array(neut_te, dtype=object)}
        np.savez_compressed(cache_te_path, **te_dict)
        gnn_te = extract_gnn_embeddings(new_te_uniq, neut_te, batch_size=128)
        np.savez_compressed(cache_te_gnn_path, **gnn_te)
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
    metric = bcfg["metric"]
    clip = bcfg["clip"]

    wcfg = json.loads((bdir / "weights.json").read_text())
    W: dict[str, float] = wcfg["weights"]
    tname: str = wcfg["target_transform"]
    blend_mode: str = wcfg["blend_mode"]
    active = set(W.keys())
    print(
        f"[{bcfg['display']}] Loaded locked weights.json: transform={tname}, blend={blend_mode}, members={W}",
        flush=True,
    )

    group = admet_group(path=str(SUITE_DIR / "data"))
    b = group.get(bcfg["tdc_name"])
    tv = b["train_val"].reset_index(drop=True)
    te = b["test"].reset_index(drop=True)
    name = b["name"]

    tv_smiles = list(tv["Drug"])
    te_smiles = list(te["Drug"])
    y_tr_raw = tv["Y"].to_numpy(dtype=np.float64)
    y_te_raw = te["Y"].to_numpy(dtype=np.float64)
    y_tr_work = _fwd_transform(y_tr_raw, tname)

    all_uniq, s2i, blocks_u, gnn_u = _load_or_build_all_features(bdir, te_smiles)
    all_rows_smiles = tv_smiles + te_smiles
    row_to_u = np.array([s2i[s] for s in all_rows_smiles], dtype=np.int64)
    blocks = {k: v[row_to_u] for k, v in blocks_u.items()}
    gnn = {k: v[row_to_u] for k, v in gnn_u.items()}

    n_tv = len(tv_smiles)
    n_te = len(te_smiles)
    tv_idx = np.arange(n_tv, dtype=np.int64)
    te_idx = np.arange(n_tv, n_tv + n_te, dtype=np.int64)

    K_fp_all_tv = None
    if active & FP_KERNEL_REG_MODELS:
        tk = time.time()
        all_idx = np.arange(n_tv + n_te, dtype=np.int64)
        K_fp_all_tv = build_fp_kernel_matrix(blocks, all_idx, tv_idx)
        print(f"  FP kernel {K_fp_all_tv.shape} computed in {time.time() - tk:.1f}s", flush=True)

    views = assemble_views(blocks, gnn)
    rdkit_fp = blocks["rdkit_fp"]

    vm_all, wo_w, wo_b = None, None, None
    gin_graphs_all = None
    if active & CHEMELEON_FT_REG_MODELS:
        vm_uniq = extract_chemeleon_atom_vm(all_uniq)
        vm_all = [vm_uniq[u] for u in row_to_u]
        cm_ref = CheMeleonDMPNN.from_checkpoint(WEIGHTS_DIR / "chemeleon" / "chemeleon_mp.pt", dropout=0.0)
        wo_w = cm_ref.W_o.weight.detach().clone()
        wo_b = cm_ref.W_o.bias.detach().clone()
        del cm_ref
    if active & GIN_FT_REG_MODELS:
        gin_uniq = [smiles_to_gin_graph(s) for s in all_uniq]
        gin_graphs_all = [gin_uniq[u] for u in row_to_u]

    def _run_one_seed(y_fit_work: np.ndarray, seed: int) -> dict[str, np.ndarray]:
        preds = fit_predict_all_reg(
            tr_idx=tv_idx,
            y_tr=y_fit_work,
            eval_idxs=[te_idx],
            views_all=views,
            rdkit_fp=rdkit_fp,
            K_fp_full=K_fp_all_tv,
            vm_all=vm_all,
            wo_w=wo_w,
            wo_b=wo_b,
            gin_graphs_all=gin_graphs_all,
            metric=metric,
            seed=seed,
            active_models=active,
        )
        out = {}
        for k, v in preds.items():
            p = v[0]
            if metric == "mae":
                p = _inv_transform(p, tname, clip)
            out[k] = p
        return out

    print(f"\n=== Official 5-Seed {bcfg['display']} Test Evaluation (Locked Ensemble) ===", flush=True)
    member_preds = {k: [] for k in W}
    ens_preds = []
    seed_scores = []
    for seed in SEEDS:
        ts = time.time()
        allp = _run_one_seed(y_tr_work, seed=seed)
        for k in W:
            member_preds[k].append({name: allp[k]})
        ens_pred = _blend_preds(allp, W, blend_mode, clip=clip)
        ens_preds.append({name: ens_pred})
        sc = _eval_metric(y_te_raw, ens_pred, metric)
        seed_scores.append(sc)
        per_m = " ".join(f"{k}={_eval_metric(y_te_raw, allp[k], metric):.4f}" for k in sorted(W))
        print(f"  seed {seed} ({time.time() - ts:.1f}s): ENS {metric}={sc:.5f} | {per_m}", flush=True)

    ens_eval = [float(x) for x in group.evaluate_many(ens_preds)[name]]
    member_eval = {k: [float(x) for x in group.evaluate_many(v)[name]] for k, v in member_preds.items()}

    # Constant-predictor null reference (median of train_val for MAE)
    const_median = float(np.median(y_tr_raw))
    null_const_mae = float(mean_absolute_error(y_te_raw, np.full_like(y_te_raw, const_median)))

    print(f"\n=== Planted Label-Permutation Negative Control (5 seeds) ===", flush=True)
    neg_preds = []
    neg_seed_scores = []
    for seed in SEEDS:
        ts = time.time()
        rng = np.random.default_rng(9000 + seed)
        y_perm_work = rng.permutation(y_tr_work)
        allp = _run_one_seed(y_perm_work, seed=seed)
        ens_pred = _blend_preds(allp, W, blend_mode, clip=clip)
        neg_preds.append({name: ens_pred})
        nsc = _eval_metric(y_te_raw, ens_pred, metric)
        neg_seed_scores.append(nsc)
        print(f"  perm seed {seed} ({time.time() - ts:.1f}s): perm ENS {metric} = {nsc:.5f}", flush=True)

    neg_eval = [float(x) for x in group.evaluate_many(neg_preds)[name]]

    # Append-only run counter in final_runs.log (NEVER overwrite!)
    log_path = bdir / "final_runs.log"
    run_num = 1
    if log_path.exists():
        run_num = len([ln for ln in log_path.read_text().splitlines() if ln.strip()]) + 1

    ts_iso = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with log_path.open("a") as f:
        f.write(
            f"run={run_num} ts={ts_iso} metric={metric} transform={tname} blend={blend_mode} "
            f"test_{metric}={ens_eval[0]:.5f}+/-{ens_eval[1]:.5f} "
            f"exact={float(np.mean(seed_scores)):.5f}+/-{float(np.std(seed_scores)):.5f} "
            f"neg_ctrl={neg_eval[0]:.5f}+/-{neg_eval[1]:.5f} "
            f"null_const_mae={null_const_mae:.5f}\n"
        )

    res = {
        "run_number": run_num,
        "timestamp_utc": ts_iso,
        "benchmark": bcfg["display"],
        "metric": metric,
        "n_train_val": n_tv,
        "n_test": n_te,
        "target_transform": tname,
        "blend_mode": blend_mode,
        "strategy": wcfg.get("strategy"),
        "weights": W,
        "cv_nested_fold_mean": wcfg.get("cv_nested_fold_mean"),
        "cv_nested_fold_std": wcfg.get("cv_nested_fold_std"),
        "cv_full_fold_mean": wcfg.get("cv_full_fold_mean"),
        f"official_5seed_test_{metric}": ens_eval,
        "exact_5seed_test": [round(float(np.mean(seed_scores)), 5), round(float(np.std(seed_scores)), 5)],
        "per_seed_test": [round(x, 5) for x in seed_scores],
        "official_5seed_members": member_eval,
        "planted_label_permutation_neg_ctrl": neg_eval,
        "exact_5seed_neg_ctrl": [round(float(np.mean(neg_seed_scores)), 5), round(float(np.std(neg_seed_scores)), 5)],
        "null_constant_median_mae": round(null_const_mae, 5),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = bdir / f"results_{bench}_run{run_num}.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n")

    # Immediately free large feature cache files after final_runs.log and results JSON are written
    for cf in list(bdir.glob("cache_*.npz")) + list(bdir.glob("cache_*.npy")):
        try:
            cf.unlink()
            print(f"  Cleaned up cache file: {cf.name}", flush=True)
        except OSError:
            pass

    print(f"\n================ FINAL {bcfg['display']} RESULT ================", flush=True)
    print(f"  Official 5-seed Test {metric.upper():8s}: {ens_eval[0]:.4f} +/- {ens_eval[1]:.4f}", flush=True)
    print(f"  Planted Neg-Control  {metric.upper():8s}: {neg_eval[0]:.4f} +/- {neg_eval[1]:.4f}", flush=True)
    if metric == "mae":
        print(f"  Null Constant-Median MAE     : {null_const_mae:.4f}", flush=True)
    print(f"  Final Run Count              : {run_num} (logged to {log_path})", flush=True)
    print(f"  Saved                        : {out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=sorted(BENCH_MAP.keys()))
    ap.add_argument("--stage", required=True, choices=["featurize", "cv", "select", "final", "all"])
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
    elif args.stage == "all":
        stage_featurize(args.bench, bdir)
        stage_cv(args.bench, bdir)
        stage_select(args.bench, bdir)
        stage_final(args.bench, bdir)


if __name__ == "__main__":
    main()
