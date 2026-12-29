#!/usr/bin/env python3
"""
Phase 2 Experiment 3 (Zero Data Leakage):
  Applicability Domain (AD) & Out-of-Distribution Reliability Curve (OECD Principle 3).
  Computes exact maximum Morgan (r=2, 2048-bit) Tanimoto similarity of every molecule
  to its training split:
    (A) Across 7 saved TDC OOF benchmarks (AMES, hERG, CYP3A4_Veith, PPBR_AZ,
        Lipophilicity_AZ, Solubility_AqSolDB, LD50_Zhu) using exact Murcko-scaffold
        5-fold splits (each validation molecule's max Tanimoto to the 4 training folds).
    (B) Across all 1,017 strictly unseen Wave 1 FDA clinical drugs against the union of
        the 6 TDC train_val splits (DILI, hERG, AMES, LD50_Zhu, PPBR_AZ, CYP3A4_Veith),
        stratifying DILIrank 2.0 and FDA Black Box Warning AUROC across Tanimoto bins
        (<0.3, 0.3-0.5, 0.5-0.7, >=0.7).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from scipy.special import logit
from scipy.stats import rankdata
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


def smiles_to_fps(smiles_list):
    fps = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            fps.append(None)
        else:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
    return fps


def max_tanimoto_to_ref(query_fps, ref_fps):
    ref_valid = [f for f in ref_fps if f is not None]
    out = np.zeros(len(query_fps), dtype=np.float64)
    for i, qf in enumerate(query_fps):
        if qf is None or not ref_valid:
            out[i] = 0.0
        else:
            sims = DataStructs.BulkTanimotoSimilarity(qf, ref_valid)
            out[i] = float(max(sims)) if sims else 0.0
    return out


def _extract_1d(arr):
    a = np.asarray(arr, dtype=np.float64)
    return a.mean(axis=0) if a.ndim == 2 else a


def bin_metrics_cls(y, p_prob, p_score, sims, metric_name):
    bins = [("<0.3", 0.0, 0.3), ("0.3-0.5", 0.3, 0.5), ("0.5-0.7", 0.5, 0.7), (">=0.7", 0.7, 1.01)]
    out = []
    for label, lo, hi in bins:
        mask = (sims >= lo) & (sims < hi)
        n = int(mask.sum())
        if n < 5:
            out.append({"bin": label, "n": n, "n_pos": int(y[mask].sum()) if n > 0 else 0, "metric": None, "brier": None})
            continue
        yb = y[mask]
        if yb.min() == yb.max():
            out.append({"bin": label, "n": n, "n_pos": int(yb.sum()), "metric": None, "brier": round(float(brier_score_loss(yb, np.clip(p_prob[mask], 0, 1))), 4)})
            continue
        val = float(average_precision_score(yb, p_score[mask]) if metric_name == "auprc" else roc_auc_score(yb, p_score[mask]))
        brier = float(brier_score_loss(yb, np.clip(p_prob[mask], 0, 1)))
        out.append({"bin": label, "n": n, "n_pos": int(yb.sum()), "metric": round(val, 4), "brier": round(brier, 4)})
    return out


def bin_metrics_reg(y, pred, sims):
    bins = [("<0.3", 0.0, 0.3), ("0.3-0.5", 0.3, 0.5), ("0.5-0.7", 0.5, 0.7), (">=0.7", 0.7, 1.01)]
    out = []
    for label, lo, hi in bins:
        mask = (sims >= lo) & (sims < hi)
        n = int(mask.sum())
        if n < 5:
            out.append({"bin": label, "n": n, "mae": None, "rmse": None})
            continue
        mae = float(mean_absolute_error(y[mask], pred[mask]))
        rmse = float(np.sqrt(np.mean((y[mask] - pred[mask]) ** 2)))
        out.append({"bin": label, "n": n, "mae": round(mae, 4), "rmse": round(rmse, 4)})
    return out


def main():
    group = admet_group(path=str(SUITE_DIR / "data"))
    results = {"tdc_oof": {}, "clinical_wave1": {}}

    print("=== EXP 3A: TDC OOF Applicability Domain (Morgan r=2 Max Tanimoto to Train Folds) ===", flush=True)
    cls_configs = [
        ("ames", "AMES", "auroc", [BENCH_ROOT / "tdc-ames/cv_oof_stage3.npz"], BENCH_ROOT / "tdc-ames/ames_weights.json"),
        ("herg_v4", "hERG", "auroc", [BENCH_ROOT / "tdc-herg/cv_oof_v4_frozen.npz", BENCH_ROOT / "tdc-herg/cv_oof_v4_r2.npz"], BENCH_ROOT / "tdc-herg/v4_weights.json"),
        ("cyp3a4i", "CYP3A4_Veith", "auprc", [SUITE_DIR / "cyp3a4i/cv_oof.npz"], SUITE_DIR / "cyp3a4i/weights.json"),
    ]
    for key, tdc_name, metric, npz_paths, w_path in cls_configs:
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
        wjson = json.load(open(w_path))
        weights = wjson.get("greedy_weights") or wjson.get("weights")
        avail = {m: wt for m, wt in weights.items() if m in z_dict}
        w_sum = sum(avail.values())
        avail = {m: wt / w_sum for m, wt in avail.items()}

        fps = smiles_to_fps(smiles)
        folds = make_scaffold_cv_splits(smiles, n_splits=5, n_repeats=1, base_seed=42)[0]
        max_sim = np.zeros(len(y), dtype=np.float64)
        pred_platt = np.zeros(len(y), dtype=np.float64)
        pred_score = np.zeros(len(y), dtype=np.float64)
        member_preds = {m: np.clip(z_dict[m], 1e-5, 1.0 - 1e-5) for m in avail}

        for tr_idx, va_idx in folds:
            tr_fps = [fps[i] for i in tr_idx]
            va_fps = [fps[i] for i in va_idx]
            max_sim[va_idx] = max_tanimoto_to_ref(va_fps, tr_fps)

            sz_tr = np.zeros(len(tr_idx))
            sz_va = np.zeros(len(va_idx))
            for m, wt in avail.items():
                zl_tr = logit(member_preds[m][tr_idx])
                zl_va = logit(member_preds[m][va_idx])
                mu, sd = float(zl_tr.mean()), float(zl_tr.std() + 1e-9)
                sz_tr += wt * ((zl_tr - mu) / sd)
                sz_va += wt * ((zl_va - mu) / sd)
            lr = LogisticRegression(C=1e6, solver="lbfgs").fit(sz_tr.reshape(-1, 1), y[tr_idx])
            pred_platt[va_idx] = lr.predict_proba(sz_va.reshape(-1, 1))[:, 1]
            pred_score[va_idx] = sz_va

        bins = bin_metrics_cls(y, pred_platt, pred_score, max_sim, metric)
        results["tdc_oof"][key] = {
            "tdc_name": tdc_name,
            "metric": metric,
            "n": int(len(y)),
            "median_max_tanimoto": round(float(np.median(max_sim)), 4),
            "bins": bins,
        }
        b_str = " | ".join(f"{b['bin']}(n={b['n']}): {b['metric']}" for b in bins)
        print(f"  {tdc_name:14s} ({metric:5s}) | med_tan={np.median(max_sim):.3f} | {b_str}", flush=True)

    reg_configs = [
        ("ppbr", "PPBR_AZ", SUITE_DIR / "ppbr/cv_oof_log1p_inv100.npz", SUITE_DIR / "ppbr/weights.json"),
        ("lipo", "Lipophilicity_AstraZeneca", SUITE_DIR / "lipo/cv_oof_raw.npz", SUITE_DIR / "lipo/weights.json"),
        ("solubility", "Solubility_AqSolDB", SUITE_DIR / "solubility/cv_oof_raw.npz", SUITE_DIR / "solubility/weights.json"),
        ("ld50", "LD50_Zhu", SUITE_DIR / "ld50/cv_oof_raw.npz", SUITE_DIR / "ld50/weights.json"),
    ]
    for key, tdc_name, npz_path, w_path in reg_configs:
        tv = group.get(tdc_name)["train_val"].reset_index(drop=True)
        smiles = list(tv["Drug"])
        z = np.load(npz_path, allow_pickle=True)
        y = np.asarray(z["y"], dtype=np.float64)
        wjson = json.load(open(w_path))
        weights = wjson.get("weights") or wjson.get("greedy_weights")
        avail = {m: wt for m, wt in weights.items() if m in z.files}
        w_sum = sum(avail.values())
        avail = {m: wt / w_sum for m, wt in avail.items()}
        ens = np.zeros(len(y), dtype=np.float64)
        for m, wt in avail.items():
            ens += wt * _extract_1d(z[m])

        fps = smiles_to_fps(smiles)
        folds = make_scaffold_cv_splits(smiles, n_splits=5, n_repeats=1, base_seed=42)[0]
        max_sim = np.zeros(len(y), dtype=np.float64)
        for tr_idx, va_idx in folds:
            max_sim[va_idx] = max_tanimoto_to_ref([fps[i] for i in va_idx], [fps[i] for i in tr_idx])

        bins = bin_metrics_reg(y, ens, max_sim)
        results["tdc_oof"][key] = {
            "tdc_name": tdc_name,
            "metric": "mae",
            "n": int(len(y)),
            "median_max_tanimoto": round(float(np.median(max_sim)), 4),
            "bins": bins,
        }
        b_str = " | ".join(f"{b['bin']}(n={b['n']}): MAE={b['mae']}" for b in bins)
        print(f"  {tdc_name:25s} (MAE  ) | med_tan={np.median(max_sim):.3f} | {b_str}", flush=True)

    print("\n=== EXP 3B: Wave 1 Unseen Clinical Cohort (N=1,017) Applicability Domain ===", flush=True)
    df = pd.read_csv(WAVE1_DATA / "clinical_predictions_zeroshot.csv")
    df["tox_mean"] = df[["pred_dili", "pred_herg", "pred_ames"]].mean(axis=1)
    df["liver_trio"] = (df["pred_dili"] + df["pred_cyp3a4i"] + np.clip(df["pred_ppbr"] / 100.0, 0.0, 1.0)) / 3.0

    # Build union fingerprints of the 6 TDC train_val splits used in Wave 1
    train_smiles = set()
    for tdc_name in ["DILI", "hERG", "AMES", "LD50_Zhu", "PPBR_AZ", "CYP3A4_Veith"]:
        tv = group.get(tdc_name)["train_val"]
        train_smiles.update(list(tv["Drug"]))
    train_fps = smiles_to_fps(list(train_smiles))
    clin_fps = smiles_to_fps(list(df["smiles"]))
    clin_max_sim = max_tanimoto_to_ref(clin_fps, train_fps)
    df["max_tan_tdc6"] = clin_max_sim
    print(f"  Wave 1 N=1,017 max Tanimoto to TDC-6 union: median={np.median(clin_max_sim):.3f}, <0.3={(clin_max_sim<0.3).sum()}, 0.3-0.5={((clin_max_sim>=0.3)&(clin_max_sim<0.5)).sum()}, 0.5-0.7={((clin_max_sim>=0.5)&(clin_max_sim<0.7)).sum()}, >=0.7={(clin_max_sim>=0.7).sum()}", flush=True)

    # Stratify FDA Black Box Warnings and DILIrank 2.0 by Tanimoto
    safe_mask = df["is_safe_comparator"].astype(bool)
    bbw_sub = df[(df["is_currently_approved"].astype(bool) & (df["black_box_warning"] == 1)) | safe_mask].copy()
    bbw_y = (bbw_sub["is_currently_approved"].astype(bool) & (bbw_sub["black_box_warning"] == 1)).astype(int).values
    bbw_bins = bin_metrics_cls(bbw_y, bbw_sub["tox_mean"].values, bbw_sub["tox_mean"].values, bbw_sub["max_tan_tdc6"].values, "auroc")

    dili_sub = df[df["dilirank_concern"].isin(["vMost-DILI-Concern", "vNo-DILI-Concern"])].copy()
    dili_y = (dili_sub["dilirank_concern"] == "vMost-DILI-Concern").astype(int).values
    dili_bins = bin_metrics_cls(dili_y, dili_sub["liver_trio"].values, dili_sub["liver_trio"].values, dili_sub["max_tan_tdc6"].values, "auroc")
    dili_ppbr_bins = bin_metrics_cls(dili_y, np.clip(dili_sub["pred_ppbr"].values / 100.0, 0, 1), dili_sub["pred_ppbr"].values, dili_sub["max_tan_tdc6"].values, "auroc")

    results["clinical_wave1"] = {
        "n_total": int(len(df)),
        "median_max_tanimoto": round(float(np.median(clin_max_sim)), 4),
        "bin_counts_all": {
            "<0.3": int((clin_max_sim < 0.3).sum()),
            "0.3-0.5": int(((clin_max_sim >= 0.3) & (clin_max_sim < 0.5)).sum()),
            "0.5-0.7": int(((clin_max_sim >= 0.5) & (clin_max_sim < 0.7)).sum()),
            ">=0.7": int((clin_max_sim >= 0.7).sum()),
        },
        "bbw_tox_mean_by_tan": bbw_bins,
        "dilirank2_liver_trio_by_tan": dili_bins,
        "dilirank2_ppbr_by_tan": dili_ppbr_bins,
    }
    print("  BBW Tox-Mean by Tan:", [(b["bin"], b["n"], b["metric"]) for b in bbw_bins], flush=True)
    print("  DILIrank Liver-Trio by Tan:", [(b["bin"], b["n"], b["metric"]) for b in dili_bins], flush=True)
    print("  DILIrank PPBR by Tan:", [(b["bin"], b["n"], b["metric"]) for b in dili_ppbr_bins], flush=True)

    (OUT_DIR / "exp3_applicability_domain.json").write_text(json.dumps(results, indent=2))
    print("\nSaved exp3_applicability_domain.json!", flush=True)


if __name__ == "__main__":
    main()
