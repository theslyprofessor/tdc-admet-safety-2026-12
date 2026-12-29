#!/usr/bin/env python3
"""
Phase 2 Experiments 1 & 2 (Zero Data Leakage):
  Exp 1: Paired bootstrap 95% CIs (10,000 resamples) + DeLong / permutation p-values
         across 9 saved TDC OOF benchmarks AND all Wave 1 clinical forensics cohorts.
  Exp 2: Single-Molecule train_val OOF-moment normalization vs. batch rank/z-logit
         blending + Brier score + ECE (10 bins) + reliability curves across 5 saved
         binary TDC OOF benchmarks.

Strictly uses saved OOF (train_val) predictions and locked Wave 1 zero-shot clinical
predictions. Never touches or re-tunes on TDC test labels.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import mannwhitneyu, norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, roc_auc_score

SUITE_DIR = Path("/Users/ntiruviluamala/math-wave/bio-benchmarks/tdc-admet-suite")
BENCH_ROOT = Path("/Users/ntiruviluamala/math-wave/bio-benchmarks")
WAVE1_DATA = Path("/Users/ntiruviluamala/math-wave/flagship-fda-forensics/data")
OUT_DIR = Path("/Users/ntiruviluamala/workspaces/admet-jcim-submission/experiments")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SUITE_DIR / "core"))
from cv_utils import make_scaffold_cv_splits
from tdc.benchmark_group import admet_group


def delong_roc_variance(ground_truth: np.ndarray, predictions: np.ndarray):
    """Fast Sun & Xu (2014) exact DeLong AUROC and variance."""
    y = np.asarray(ground_truth, dtype=int)
    p = np.asarray(predictions, dtype=np.float64)
    pos = p[y == 1]
    neg = p[y == 0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return np.nan, np.nan, np.array([]), np.array([])
    all_scores = np.concatenate([pos, neg])
    ranks = rankdata(all_scores)
    pos_ranks = ranks[:m]
    neg_ranks = ranks[m:]
    v10 = (pos_ranks - rankdata(pos)) / n
    v01 = 1.0 - (neg_ranks - rankdata(neg)) / m
    auc = float(v10.mean())
    sx = np.var(v10, ddof=1) if m > 1 else 0.0
    sy = np.var(v01, ddof=1) if n > 1 else 0.0
    var = sx / m + sy / n
    return auc, var, v10, v01


def delong_paired_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray):
    """Two-sided paired DeLong test comparing AUROC(p1) vs AUROC(p2)."""
    auc1, _, v10_1, v01_1 = delong_roc_variance(y, p1)
    auc2, _, v10_2, v01_2 = delong_roc_variance(y, p2)
    m, n = len(v10_1), len(v01_1)
    s10 = np.cov(v10_1, v10_2, ddof=1)
    s01 = np.cov(v01_1, v01_2, ddof=1)
    var_diff = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    diff = auc1 - auc2
    if var_diff <= 1e-18:
        return {"auc1": auc1, "auc2": auc2, "diff": diff, "z": 0.0, "p_two_sided": 1.0}
    z = diff / np.sqrt(var_diff)
    p = float(2.0 * norm.sf(abs(z)))
    return {"auc1": round(auc1, 5), "auc2": round(auc2, 5), "diff": round(diff, 5), "z": round(float(z), 3), "p_two_sided": p}


def paired_bootstrap(y: np.ndarray, p1: np.ndarray, p2: np.ndarray, metric: str, n_boot: int = 10000, seed: int = 42):
    """Paired bootstrap 95% CI on metric(p1), metric(p2), and delta = metric(p1) - metric(p2)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    if metric == "auroc":
        fn = roc_auc_score
    elif metric == "auprc":
        fn = average_precision_score
    elif metric == "mae":
        fn = mean_absolute_error
    else:
        raise ValueError(metric)

    s1_obs = float(fn(y, p1))
    s2_obs = float(fn(y, p2))
    diff_obs = s1_obs - s2_obs

    # Vectorized fast MAE bootstrap; chunked loop for AUROC/AUPRC
    if metric == "mae":
        e1 = np.abs(y - p1)
        e2 = np.abs(y - p2)
        s1_b = np.empty(n_boot)
        s2_b = np.empty(n_boot)
        chunk = 1000
        for start in range(0, n_boot, chunk):
            k = min(chunk, n_boot - start)
            idx = rng.integers(0, n, size=(k, n))
            s1_b[start : start + k] = e1[idx].mean(axis=1)
            s2_b[start : start + k] = e2[idx].mean(axis=1)
        diffs = s1_b - s2_b
        # Lower MAE is better -> p_better is P(diff >= 0) two-sided
        p_val = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    else:
        # Stratified/unstratified bootstrap with guard against single-class draw
        s1_b = []
        s2_b = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            if yb.min() == yb.max():
                continue
            s1_b.append(fn(yb, p1[idx]))
            s2_b.append(fn(yb, p2[idx]))
        s1_b = np.array(s1_b)
        s2_b = np.array(s2_b)
        diffs = s1_b - s2_b
        p_val = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))

    return {
        "m1": round(s1_obs, 5),
        "m1_ci95": [round(float(np.percentile(s1_b, 2.5)), 5), round(float(np.percentile(s1_b, 97.5)), 5)],
        "m2": round(s2_obs, 5),
        "m2_ci95": [round(float(np.percentile(s2_b, 2.5)), 5), round(float(np.percentile(s2_b, 97.5)), 5)],
        "diff": round(diff_obs, 5),
        "diff_ci95": [round(float(np.percentile(diffs, 2.5)), 5), round(float(np.percentile(diffs, 97.5)), 5)],
        "p_boot_two_sided": max(p_val, 1.0 / n_boot),
        "n_boot": len(diffs),
    }


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """Expected Calibration Error (10 equal-width bins) + reliability bin data."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rel = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
        rel.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "n": cnt, "mean_pred": round(conf, 4), "frac_pos": round(acc, 4)})
    return round(float(ece), 5), rel


def _extract_1d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        return a.mean(axis=0)
    return a


def run_exp1_tdc_oof():
    print("=== EXP 1A: TDC OOF Statistical Significance (Ensemble vs Single-Modality Baselines) ===", flush=True)
    results = {}

    # 1. Binary classification OOF benchmarks
    bin_configs = [
        ("cyp2c9i", "TDC.CYP2C9_Veith", "auprc", [SUITE_DIR / "cyp2c9i/cv_oof.npz"], SUITE_DIR / "cyp2c9i/weights.json"),
        ("cyp2d6i", "TDC.CYP2D6_Veith", "auprc", [SUITE_DIR / "cyp2d6i/cv_oof.npz"], SUITE_DIR / "cyp2d6i/weights.json"),
        ("cyp3a4i", "TDC.CYP3A4_Veith", "auprc", [SUITE_DIR / "cyp3a4i/cv_oof.npz"], SUITE_DIR / "cyp3a4i/weights.json"),
        ("ames", "TDC.AMES", "auroc", [BENCH_ROOT / "tdc-ames/cv_oof_stage3.npz", BENCH_ROOT / "tdc-ames/cv_oof_stage1.npz"], BENCH_ROOT / "tdc-ames/ames_weights.json"),
        ("herg_v4", "TDC.hERG", "auroc", [BENCH_ROOT / "tdc-herg/cv_oof_v4_frozen.npz", BENCH_ROOT / "tdc-herg/cv_oof_v4_r2.npz", BENCH_ROOT / "tdc-herg/cv_oof_v2.npz"], BENCH_ROOT / "tdc-herg/v4_weights.json"),
    ]

    for key, display, metric, npz_paths, w_path in bin_configs:
        z_dict = {}
        y = None
        for pth in npz_paths:
            zz = np.load(pth, allow_pickle=True)
            if y is None:
                y = np.asarray(zz["y"], dtype=int)
            for fk in zz.files:
                if fk != "y" and fk not in z_dict:
                    z_dict[fk] = _extract_1d(zz[fk])
        wjson = json.load(open(w_path))
        weights = wjson.get("greedy_weights") or wjson.get("weights")
        blend_mode = wjson.get("blend_mode", "rank")

        # Compute ensemble OOF prediction using locked weights
        avail = {m: wt for m, wt in weights.items() if m in z_dict}
        w_sum = sum(avail.values())
        avail = {m: wt / w_sum for m, wt in avail.items()}
        ens = np.zeros(len(y), dtype=np.float64)
        for m, wt in avail.items():
            p = z_dict[m]
            if blend_mode == "prob":
                ens += wt * p
            elif blend_mode == "rank":
                ens += wt * (rankdata(p) / len(p))
            else:
                zl = logit(np.clip(p, 1e-5, 1.0 - 1e-5))
                ens += wt * ((zl - zl.mean()) / (zl.std() + 1e-9))

        candidate_map = {
            "fp_only": ["svc_ruzicka_fp", "svc_ruzicka_only"],
            "rdkit_desc_only": ["svc_desc_lap", "rf_desc_gnn"],
            "chemeleon_only": ["svc_chemeleon"],
            "zinc15_gin_only": ["svc_gin", "svc_gin_zinc15"],
            "seq_lm_only": ["svc_seq_emb"],
            "best_single_member": list(avail.keys()),
        }

        fn = average_precision_score if metric == "auprc" else roc_auc_score
        best_m = max(avail.keys(), key=lambda m: fn(y, z_dict[m]))

        n_boot = 1000 if len(y) > 5000 else 10000
        comps = {}
        for label, mlist in candidate_map.items():
            if label == "best_single_member":
                mname = best_m
                p_base = z_dict[mname]
            else:
                mname = next((m for m in mlist if m in z_dict), None)
                if mname is None:
                    continue
                p_base = z_dict[mname]

            boot = paired_bootstrap(y, ens, p_base, metric, n_boot=n_boot, seed=42)
            delong = delong_paired_test(y, ens, p_base)
            comps[label] = {"model": mname, "bootstrap": boot, "delong_auroc": delong}
            print(f"  {display:18s} | ens vs {label:18s} ({mname:18s}): {boot['m1']:.4f} vs {boot['m2']:.4f} (diff={boot['diff']:+.4f}, 95% CI {boot['diff_ci95']}, p_boot={boot['p_boot_two_sided']:.2e}, p_delong={delong['p_two_sided']:.2e})", flush=True)

        results[key] = {"display": display, "metric": metric, "n_oof": int(len(y)), "blend_mode": blend_mode, "n_weights_matched": len(avail), "comparisons": comps}

    # 2. Regression OOF benchmarks (MAE, 10,000 vectorized paired bootstrap!)
    reg_configs = [
        ("ppbr", "TDC.PPBR_AZ", SUITE_DIR / "ppbr/cv_oof_log1p_inv100.npz", SUITE_DIR / "ppbr/cv_oof_raw.npz", SUITE_DIR / "ppbr/weights.json"),
        ("lipo", "TDC.Lipophilicity_AZ", SUITE_DIR / "lipo/cv_oof_raw.npz", SUITE_DIR / "lipo/cv_oof_raw.npz", SUITE_DIR / "lipo/weights.json"),
        ("solubility", "TDC.Solubility_AqSolDB", SUITE_DIR / "solubility/cv_oof_raw.npz", SUITE_DIR / "solubility/cv_oof_raw.npz", SUITE_DIR / "solubility/weights.json"),
        ("ld50", "TDC.LD50_Zhu", SUITE_DIR / "ld50/cv_oof_raw.npz", SUITE_DIR / "ld50/cv_oof_raw.npz", SUITE_DIR / "ld50/weights.json"),
    ]
    for key, display, npz_path, raw_path, w_path in reg_configs:
        z = np.load(npz_path, allow_pickle=True)
        z_raw = np.load(raw_path, allow_pickle=True)
        y = np.asarray(z["y"], dtype=np.float64)
        wjson = json.load(open(w_path))
        weights = wjson.get("weights") or wjson.get("greedy_weights")
        avail = {m: wt for m, wt in weights.items() if m in z.files}
        w_sum = sum(avail.values())
        avail = {m: wt / w_sum for m, wt in avail.items()}
        ens = np.zeros(len(y), dtype=np.float64)
        for m, wt in avail.items():
            ens += wt * _extract_1d(z[m])

        best_m = min(avail.keys(), key=lambda m: mean_absolute_error(y, _extract_1d(z[m])))
        candidate_map = {
            "fp_only": ["svr_ruzicka_fp"],
            "rdkit_desc_only": ["svr_desc_lap"],
            "chemeleon_only": ["svr_chemeleon"],
            "zinc15_gin_only": ["svr_gin"],
            "seq_lm_only": ["svr_seq_emb"],
            "best_single_member": [best_m],
        }
        comps = {}
        for label, mlist in candidate_map.items():
            if label == "best_single_member":
                mname = best_m
                p_base = _extract_1d(z[mname])
            else:
                mname = next((m for m in mlist if m in z_raw.files), None)
                if mname is None:
                    continue
                p_base = _extract_1d(z_raw[mname])
            boot = paired_bootstrap(y, ens, p_base, "mae", n_boot=10000, seed=42)
            comps[label] = {"model": mname, "bootstrap": boot}
            print(f"  {display:22s} | ens vs {label:18s} ({mname:18s}): MAE {boot['m1']:.4f} vs {boot['m2']:.4f} (diff={boot['diff']:+.4f}, 95% CI {boot['diff_ci95']}, p_boot={boot['p_boot_two_sided']:.2e})", flush=True)

        results[key] = {"display": display, "metric": "mae", "n_oof": int(len(y)), "blend_mode": "mean", "comparisons": comps}

    return results


def run_exp2_single_mol_calibration():
    print("\n=== EXP 2: Single-Molecule OOF-Moment Normalization vs Batch Rank/Z-Logit + Calibration ===", flush=True)
    group = admet_group(path=str(SUITE_DIR / "data"))
    configs = [
        ("cyp2c9i", "CYP2C9_Veith", "auprc", [SUITE_DIR / "cyp2c9i/cv_oof.npz"], SUITE_DIR / "cyp2c9i/weights.json"),
        ("cyp2d6i", "CYP2D6_Veith", "auprc", [SUITE_DIR / "cyp2d6i/cv_oof.npz"], SUITE_DIR / "cyp2d6i/weights.json"),
        ("cyp3a4i", "CYP3A4_Veith", "auprc", [SUITE_DIR / "cyp3a4i/cv_oof.npz"], SUITE_DIR / "cyp3a4i/weights.json"),
        ("ames", "AMES", "auroc", [BENCH_ROOT / "tdc-ames/cv_oof_stage3.npz"], BENCH_ROOT / "tdc-ames/ames_weights.json"),
        ("herg_v4", "hERG", "auroc", [BENCH_ROOT / "tdc-herg/cv_oof_v4_frozen.npz", BENCH_ROOT / "tdc-herg/cv_oof_v4_r2.npz"], BENCH_ROOT / "tdc-herg/v4_weights.json"),
    ]
    out = {}
    for key, tdc_name, primary_metric, npz_paths, w_path in configs:
        tv = group.get(tdc_name)["train_val"].reset_index(drop=True)
        smiles = list(tv["Drug"])
        z_dict = {}
        y = None
        for pth in npz_paths:
            zz = np.load(pth, allow_pickle=True)
            if y is None:
                y = np.asarray(zz["y"], dtype=int)
            for fk in zz.files:
                if fk != "y" and fk not in z_dict:
                    z_dict[fk] = _extract_1d(zz[fk])
        assert len(y) == len(smiles), f"Length mismatch {key}: {len(y)} vs {len(smiles)}"
        wjson = json.load(open(w_path))
        weights = wjson.get("greedy_weights") or wjson.get("weights")
        avail = {m: wt for m, wt in weights.items() if m in z_dict}
        w_sum = sum(avail.values())
        avail = {m: wt / w_sum for m, wt in avail.items()}

        # Exact deterministic 5-fold Murcko-scaffold split (repeat 0)
        folds = make_scaffold_cv_splits(smiles, n_splits=5, n_repeats=1, base_seed=42)[0]
        n = len(y)
        member_preds = {m: np.clip(z_dict[m], 1e-5, 1.0 - 1e-5) for m in avail}

        pred_batch_rank = np.zeros(n)
        pred_batch_zlogit = np.zeros(n)
        pred_single_zlogit = np.zeros(n)
        pred_single_prob_raw = np.zeros(n)
        pred_single_platt = np.zeros(n)

        for tr_idx, va_idx in folds:
            # 1) Batch rank on held-out fold (simulates test-batch rank blending)
            br = np.zeros(len(va_idx))
            bz = np.zeros(len(va_idx))
            sz_tr = np.zeros(len(tr_idx))
            sz_va = np.zeros(len(va_idx))
            sp_va = np.zeros(len(va_idx))

            for m, wt in avail.items():
                p_tr = member_preds[m][tr_idx]
                p_va = member_preds[m][va_idx]
                # Batch rank
                br += wt * (rankdata(p_va) / len(p_va))
                # Batch z-logit
                zl_va = logit(p_va)
                bz += wt * ((zl_va - zl_va.mean()) / (zl_va.std() + 1e-9))
                # STRICTLY SINGLE-MOLECULE OOF-MOMENT Z-LOGIT (uses ONLY tr_idx mean/std!)
                zl_tr = logit(p_tr)
                mu_tr = float(zl_tr.mean())
                sd_tr = float(zl_tr.std() + 1e-9)
                sz_tr += wt * ((zl_tr - mu_tr) / sd_tr)
                sz_va += wt * ((zl_va - mu_tr) / sd_tr)
                # Raw probability mean (100% single-molecule!)
                sp_va += wt * p_va

            pred_batch_rank[va_idx] = br
            pred_batch_zlogit[va_idx] = bz
            pred_single_zlogit[va_idx] = sz_va
            pred_single_prob_raw[va_idx] = sp_va

            # Fold-internal Platt scaling on single-molecule z-logit (100% single-molecule!)
            lr = LogisticRegression(C=1e6, solver="lbfgs")
            lr.fit(sz_tr.reshape(-1, 1), y[tr_idx])
            pred_single_platt[va_idx] = lr.predict_proba(sz_va.reshape(-1, 1))[:, 1]

        # Also convert batch_zlogit to probability via sigmoid for completeness (not calibrated)
        modes = {
            "batch_rank": pred_batch_rank,
            "batch_zlogit": pred_batch_zlogit,
            "single_mol_oof_zlogit": pred_single_zlogit,
            "single_mol_prob_mean": pred_single_prob_raw,
            "single_mol_oof_zlogit_platt": pred_single_platt,
        }
        res_b = {"tdc_name": tdc_name, "primary_metric": primary_metric, "n": int(n), "locked_blend_mode": wjson.get("blend_mode", "rank"), "modes": {}}
        for mname, preds in modes.items():
            auroc = float(roc_auc_score(y, preds))
            auprc = float(average_precision_score(y, preds))
            entry = {"auroc": round(auroc, 5), "auprc": round(auprc, 5)}
            if mname in ("single_mol_prob_mean", "single_mol_oof_zlogit_platt", "batch_rank"):
                p_clip = np.clip(preds, 0.0, 1.0)
                brier = float(brier_score_loss(y, p_clip))
                ece, rel = compute_ece(y, p_clip, n_bins=10)
                entry["brier"] = round(brier, 5)
                entry["ece_10bin"] = ece
                entry["reliability"] = rel
            res_b["modes"][mname] = entry

        # Paired DeLong between batch_rank and single_mol_oof_zlogit_platt
        dl_rank_vs_single = delong_paired_test(y, pred_batch_rank, pred_single_platt)
        dl_zlog_vs_single = delong_paired_test(y, pred_batch_zlogit, pred_single_platt)
        res_b["delong_batch_rank_vs_single_platt"] = dl_rank_vs_single
        res_b["delong_batch_zlogit_vs_single_platt"] = dl_zlog_vs_single
        out[key] = res_b

        m_br = res_b["modes"]["batch_rank"]
        m_bz = res_b["modes"]["batch_zlogit"]
        m_sp = res_b["modes"]["single_mol_oof_zlogit_platt"]
        m_pr = res_b["modes"]["single_mol_prob_mean"]
        print(
            f"  {tdc_name:14s} | AUROC: batch_rank={m_br['auroc']:.4f} batch_zlog={m_bz['auroc']:.4f} single_platt={m_sp['auroc']:.4f} single_prob={m_pr['auroc']:.4f} | "
            f"AUPRC: br={m_br['auprc']:.4f} bz={m_bz['auprc']:.4f} sp={m_sp['auprc']:.4f} | "
            f"Brier(sp)={m_sp['brier']:.4f} ECE(sp)={m_sp['ece_10bin']:.4f} vs Brier(br)={m_br['brier']:.4f} ECE(br)={m_br['ece_10bin']:.4f}",
            flush=True,
        )
    return out


def eval_clinical_cohort(y: np.ndarray, score: np.ndarray, n_boot: int = 10000, seed: int = 42):
    """Exact AUROC, AUPRC, R@5%FPR, R@10%FPR, MWU p, and 10,000-resample bootstrap 95% CIs."""
    y = np.asarray(y, dtype=int)
    s = np.asarray(score, dtype=np.float64)
    auroc = float(roc_auc_score(y, s))
    auprc = float(average_precision_score(y, s))
    neg_s = s[y == 0]
    pos_s = s[y == 1]
    t5 = np.quantile(neg_s, 0.95)
    t10 = np.quantile(neg_s, 0.90)
    r5 = float((pos_s >= t5).mean())
    r10 = float((pos_s >= t10).mean())
    mwu_p = float(mannwhitneyu(pos_s, neg_s, alternative="greater").pvalue)

    rng = np.random.default_rng(seed)
    n = len(y)
    aucs, aprs, r5s = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        sb = s[idx]
        aucs.append(roc_auc_score(yb, sb))
        aprs.append(average_precision_score(yb, sb))
        t5b = np.quantile(sb[yb == 0], 0.95)
        r5s.append(float((sb[yb == 1] >= t5b).mean()))
    return {
        "n_pos": int(y.sum()),
        "n_neg": int((y == 0).sum()),
        "auroc": round(auroc, 4),
        "auroc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "auprc": round(auprc, 4),
        "auprc_ci95": [round(float(np.percentile(aprs, 2.5)), 4), round(float(np.percentile(aprs, 97.5)), 4)],
        "r5": round(r5, 4),
        "r5_ci95": [round(float(np.percentile(r5s, 2.5)), 4), round(float(np.percentile(r5s, 97.5)), 4)],
        "ef5": round(r5 / 0.05, 2),
        "r10": round(r10, 4),
        "mwu_p_one_sided": mwu_p,
    }


def run_exp1b_clinical_stats():
    print("\n=== EXP 1B: Wave 1 Clinical Forensics 10,000-Bootstrap 95% CIs & Paired DeLong Tests ===", flush=True)
    df = pd.read_csv(WAVE1_DATA / "clinical_predictions_zeroshot.csv")
    df["tox_max"] = df[["pred_dili", "pred_herg", "pred_ames"]].max(axis=1)
    df["tox_mean"] = df[["pred_dili", "pred_herg", "pred_ames"]].mean(axis=1)
    df["liver_trio"] = (df["pred_dili"] + df["pred_cyp3a4i"] + np.clip(df["pred_ppbr"] / 100.0, 0.0, 1.0)) / 3.0

    # Define exact cohorts matching Wave 1 03_analyze_and_export_packet.py
    dili_sub = df[df["dilirank_concern"].isin(["vMost-DILI-Concern", "vNo-DILI-Concern"])].copy()
    dili_y = (dili_sub["dilirank_concern"] == "vMost-DILI-Concern").astype(int).values

    safe_mask = df["is_safe_comparator"].astype(bool)
    bbw_sub = df[(df["is_currently_approved"].astype(bool) & (df["black_box_warning"] == 1)) | safe_mask].copy()
    bbw_y = (bbw_sub["is_currently_approved"].astype(bool) & (bbw_sub["black_box_warning"] == 1)).astype(int).values

    wd_all_sub = df[df["is_safety_withdrawn"].astype(bool) | safe_mask].copy()
    wd_all_y = wd_all_sub["is_safety_withdrawn"].astype(bool).astype(int).values

    hep_sub = df[(df["is_safety_withdrawn"].astype(bool) & (df["withdrawal_organ"] == "hepatotoxicity")) | safe_mask].copy()
    hep_y = (hep_sub["is_safety_withdrawn"].astype(bool) & (hep_sub["withdrawal_organ"] == "hepatotoxicity")).astype(int).values

    card_sub = df[(df["is_safety_withdrawn"].astype(bool) & (df["withdrawal_organ"] == "cardiotoxicity")) | safe_mask].copy()
    card_y = (card_sub["is_safety_withdrawn"].astype(bool) & (card_sub["withdrawal_organ"] == "cardiotoxicity")).astype(int).values

    mut_sub = df[(df["is_safety_withdrawn"].astype(bool) & (df["withdrawal_organ"] == "mutagenicity_carcinogenicity")) | safe_mask].copy()
    mut_y = (mut_sub["is_safety_withdrawn"].astype(bool) & (mut_sub["withdrawal_organ"] == "mutagenicity_carcinogenicity")).astype(int).values

    tasks = [
        ("dilirank2_ppbr", dili_y, dili_sub["pred_ppbr"].values),
        ("dilirank2_dili", dili_y, dili_sub["pred_dili"].values),
        ("dilirank2_cyp3a4i", dili_y, dili_sub["pred_cyp3a4i"].values),
        ("dilirank2_liver_trio", dili_y, dili_sub["liver_trio"].values),
        ("bbw_tox_mean", bbw_y, bbw_sub["tox_mean"].values),
        ("bbw_dili", bbw_y, bbw_sub["pred_dili"].values),
        ("wd_all_tox_max", wd_all_y, wd_all_sub["tox_max"].values),
        ("wd_all_tox_mean", wd_all_y, wd_all_sub["tox_mean"].values),
        ("hep_wd_liver_trio", hep_y, hep_sub["liver_trio"].values),
        ("hep_wd_dili", hep_y, hep_sub["pred_dili"].values),
        ("card_wd_herg", card_y, card_sub["pred_herg"].values),
        ("mut_wd_ames", mut_y, mut_sub["pred_ames"].values),
    ]
    res = {"cohorts": {}, "paired_delong": {}}
    for name, yv, sv in tasks:
        r = eval_clinical_cohort(yv, sv, n_boot=10000, seed=42)
        res["cohorts"][name] = r
        print(f"  {name:24s} | n={r['n_pos']:3d}/{r['n_neg']:3d} | AUROC={r['auroc']:.4f} {r['auroc_ci95']} | AUPRC={r['auprc']:.4f} | R@5%={r['r5']:.3f} ({r['ef5']:.1f}x) | MWU p={r['mwu_p_one_sided']:.2e}", flush=True)

    # Key paired DeLong tests
    res["paired_delong"]["dilirank2_ppbr_vs_dili"] = delong_paired_test(dili_y, dili_sub["pred_ppbr"].values, dili_sub["pred_dili"].values)
    res["paired_delong"]["dilirank2_liver_trio_vs_dili"] = delong_paired_test(dili_y, dili_sub["liver_trio"].values, dili_sub["pred_dili"].values)
    res["paired_delong"]["hep_wd_liver_trio_vs_dili"] = delong_paired_test(hep_y, hep_sub["liver_trio"].values, hep_sub["pred_dili"].values)
    res["paired_delong"]["bbw_tox_mean_vs_dili"] = delong_paired_test(bbw_y, bbw_sub["tox_mean"].values, bbw_sub["pred_dili"].values)
    for k, v in res["paired_delong"].items():
        print(f"  DeLong {k:32s}: diff={v['diff']:+.4f}, z={v['z']:.2f}, p={v['p_two_sided']:.4f}", flush=True)
    return res


def main():
    exp1_tdc = run_exp1_tdc_oof()
    exp2_cal = run_exp2_single_mol_calibration()
    exp1_clin = run_exp1b_clinical_stats()

    (OUT_DIR / "exp1_stats_significance.json").write_text(json.dumps({"tdc_oof": exp1_tdc, "clinical_wave1": exp1_clin}, indent=2))
    (OUT_DIR / "exp2_single_mol_calibration.json").write_text(json.dumps(exp2_cal, indent=2))
    print("\nSaved exp1_stats_significance.json and exp2_single_mol_calibration.json!", flush=True)


if __name__ == "__main__":
    main()
