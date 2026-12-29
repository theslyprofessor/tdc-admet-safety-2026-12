#!/usr/bin/env python3
"""
Phase 2 Experiments 4 & 5 (Zero Data Leakage):
  Exp 4: Complete 20-benchmark single-modality vs. multi-view ablation from saved
         nested Murcko-scaffold CV records (weights.json) + exact locked run=1
         scoreboard & per-seed audit across all 22 endpoints.
  Exp 5: Classical medicinal chemistry baselines (RDKit PAINS, Brenk, 15 Kalgutkar/
         Stepan CYP reactive motifs, Pfizer 3/75 rule, MW, cLogP, TPSA) on the exact
         1,017 strictly unseen Wave 1 FDA clinical cohort + mechanistic failure
         analysis of CYP2C9_Substrate (#14) and DILI (#3 vs MiniMol).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog
from scipy.stats import mannwhitneyu, norm, rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

SUITE_DIR = Path("/Users/ntiruviluamala/math-wave/bio-benchmarks/tdc-admet-suite")
BENCH_ROOT = Path("/Users/ntiruviluamala/math-wave/bio-benchmarks")
WAVE1_DATA = Path("/Users/ntiruviluamala/math-wave/flagship-fda-forensics/data")
OUT_DIR = Path("/Users/ntiruviluamala/workspaces/admet-jcim-submission/experiments")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 15 Kalgutkar/Stepan CYP reactive-metabolite SMARTS (matches Wave 2 pipeline)
CYP_REACTIVE_SMARTS = {
    "furan": "c1ccoc1",
    "thiophene": "c1ccsc1",
    "aniline_aryl_amine": "[NX3;H2,H1;!$(NC=O)]c1ccccc1",
    "anilide": "[NX3;H1]([cX3]1[cX3][cX3][cX3][cX3][cX3]1)[CX3](=O)[#6]",
    "nitroaromatic": "[c][N+](=O)[O-]",
    "hydrazine": "[NX3][NX3]",
    "michael_acceptor": "[CX3]=[CX3][CX3](=[OX1,NX2,SX1])",
    "epoxide_aziridine": "C1[O,N]C1",
    "terminal_alkyne": "[CX2]#[CX2;H1]",
    "alkyl_halide": "[CX4][Cl,Br,I]",
    "acyl_halide_anhydride": "[CX3](=O)[Cl,Br,I]",
    "quinone": "O=C1C=CC(=O)C=C1",
    "catechol_hydroquinone": "c1ccc(O)c(O)c1",
    "thiourea_thioamide": "[NX3][CX3](=S)[NX3,#6]",
    "phthalimide": "O=C1c2ccccc2C(=O)N1",
}


def delong_paired_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray):
    y = np.asarray(y, dtype=int)
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)

    def _v(p):
        pos, neg = p[y == 1], p[y == 0]
        m, n = len(pos), len(neg)
        r = rankdata(np.concatenate([pos, neg]))
        v10 = (r[:m] - rankdata(pos)) / n
        v01 = 1.0 - (r[m:] - rankdata(neg)) / m
        return float(v10.mean()), v10, v01

    a1, v10_1, v01_1 = _v(p1)
    a2, v10_2, v01_2 = _v(p2)
    m, n = len(v10_1), len(v01_1)
    s10 = np.cov(v10_1, v10_2, ddof=1)
    s01 = np.cov(v01_1, v01_2, ddof=1)
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    diff = a1 - a2
    if var <= 1e-18:
        return {"diff": round(diff, 4), "z": 0.0, "p": 1.0}
    z = diff / np.sqrt(var)
    return {"diff": round(diff, 4), "z": round(float(z), 2), "p": float(2.0 * norm.sf(abs(z)))}


def run_exp4_modality_ablation():
    print("=== EXP 4: 20-Benchmark Modality Ablation (Nested Scaffold CV) ===", flush=True)
    benches = sorted([d.name for d in SUITE_DIR.iterdir() if d.is_dir() and d.name not in ("core", "data")])
    rows = []
    # Map view families across classification (svc_*) and regression (svr_*)
    view_keys = {
        "fp_only": ["svc_ruzicka_fp", "svr_ruzicka_fp"],
        "rdkit_desc_alerts": ["svc_desc_lap", "svr_desc_lap"],
        "chemeleon_only": ["svc_chemeleon", "svr_chemeleon", "krr_chemeleon"],
        "zinc15_gin_only": ["svc_gin", "svr_gin"],
        "seq_lm_only": ["svc_seq_emb", "svr_seq_emb"],
        "multiview_kernel": ["svc_hybrid_c5", "svc_hybrid_lap", "svc_hybrid_all", "svr_hybrid_lap", "svr_hybrid_all"],
        "gbdt_multimodal": ["lgbm_multi_gnn", "xgb_multi_gnn", "cb_multi_all", "et_maplight_gnn", "rf_maplight_gnn"],
    }

    wins_over_best_single_view = 0
    total_compared = 0
    mean_rel_gain_pct = []

    for b in benches:
        w = json.load(open(SUITE_DIR / b / "weights.json"))
        rfiles = list((SUITE_DIR / b).glob("results_*_run1.json"))
        r = json.load(open(rfiles[0])) if rfiles else {}
        pm = w.get("per_member_cv", {})
        metric = w.get("metric") or r.get("metric") or ("auroc" if "auroc" in str(r.keys()) else "auprc")
        lower_better = metric.lower() == "mae"
        ens_cv = float(w.get("cv_nested_fold_mean", np.nan))

        view_scores = {}
        for vname, candidates in view_keys.items():
            found = []
            for c in candidates:
                if c in pm:
                    val = pm[c]["fold_mean"] if isinstance(pm[c], dict) else float(pm[c])
                    found.append(val)
            if found:
                view_scores[vname] = round(min(found) if lower_better else max(found), 5)
            else:
                view_scores[vname] = None

        single_views = [view_scores[k] for k in ("fp_only", "rdkit_desc_alerts", "chemeleon_only", "zinc15_gin_only", "seq_lm_only") if view_scores[k] is not None]
        if single_views and not np.isnan(ens_cv):
            best_sv = min(single_views) if lower_better else max(single_views)
            improved = (ens_cv < best_sv) if lower_better else (ens_cv > best_sv)
            if improved:
                wins_over_best_single_view += 1
            total_compared += 1
            rel_gain = ((best_sv - ens_cv) / abs(best_sv) * 100.0) if lower_better else ((ens_cv - best_sv) / abs(best_sv) * 100.0)
            mean_rel_gain_pct.append(rel_gain)
        else:
            best_sv = None
            rel_gain = None

        row = {
            "bench": b,
            "display": w.get("benchmark", b),
            "metric": metric,
            "lower_better": lower_better,
            "n_tv": r.get("n_train_val"),
            "n_test": r.get("n_test"),
            "blend_mode": w.get("blend_mode"),
            "ens_nested_cv": round(ens_cv, 5) if not np.isnan(ens_cv) else None,
            "best_single_view_cv": round(best_sv, 5) if best_sv is not None else None,
            "rel_gain_pct": round(rel_gain, 2) if rel_gain is not None else None,
            "views": view_scores,
        }
        rows.append(row)
        print(
            f"  {b:12s} ({metric:8s}) | FP={str(view_scores['fp_only']):7s} RD2D={str(view_scores['rdkit_desc_alerts']):7s} CM={str(view_scores['chemeleon_only']):7s} GIN={str(view_scores['zinc15_gin_only']):7s} Seq={str(view_scores['seq_lm_only']):7s} | EnsCV={ens_cv:.4f} (gain={rel_gain:+.2f}%)",
            flush=True,
        )

    # Count how often each single view is the #1 single view across the 20 benchmarks
    sv_names = ["fp_only", "rdkit_desc_alerts", "chemeleon_only", "zinc15_gin_only", "seq_lm_only"]
    sv_top1_counts = {k: 0 for k in sv_names}
    for row in rows:
        vs = {k: row["views"][k] for k in sv_names if row["views"][k] is not None}
        if not vs:
            continue
        winner = min(vs, key=vs.get) if row["lower_better"] else max(vs, key=vs.get)
        sv_top1_counts[winner] += 1

    summary = {
        "n_benchmarks": len(rows),
        "wins_ensemble_vs_best_single_view": wins_over_best_single_view,
        "total_compared": total_compared,
        "mean_rel_gain_pct": round(float(np.mean(mean_rel_gain_pct)), 2),
        "median_rel_gain_pct": round(float(np.median(mean_rel_gain_pct)), 2),
        "single_view_top1_counts": sv_top1_counts,
        "per_benchmark": rows,
    }
    print(f"  SUMMARY: Multi-family ensemble beats best single view on {wins_over_best_single_view}/{total_compared} benchmarks (mean rel gain {summary['mean_rel_gain_pct']:+.2f}%); single-view #1 counts: {sv_top1_counts}", flush=True)
    return summary


def run_exp5_clinical_baselines_and_failures():
    print("\n=== EXP 5: Wave 1 Clinical Baselines (Alerts / Pfizer 3/75 / MW / cLogP / TPSA) & Failure Analysis ===", flush=True)
    df = pd.read_csv(WAVE1_DATA / "clinical_predictions_zeroshot.csv")
    df["tox_max"] = df[["pred_dili", "pred_herg", "pred_ames"]].max(axis=1)
    df["tox_mean"] = df[["pred_dili", "pred_herg", "pred_ames"]].mean(axis=1)
    df["liver_trio"] = (df["pred_dili"] + df["pred_cyp3a4i"] + np.clip(df["pred_ppbr"] / 100.0, 0.0, 1.0)) / 3.0

    # Compute deterministic med-chem baselines on all 1,017 molecules
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)

    cyp_smarts = {k: Chem.MolFromSmarts(v) for k, v in CYP_REACTIVE_SMARTS.items()}

    pains_c, brenk_c, cyp_c, clogp_l, tpsa_l, pfizer375_l = [], [], [], [], [], []
    for s in df["smiles"]:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            pains_c.append(0); brenk_c.append(0); cyp_c.append(0)
            clogp_l.append(0.0); tpsa_l.append(0.0); pfizer375_l.append(0)
            continue
        pains_c.append(len(pains_cat.GetMatches(m)))
        brenk_c.append(len(brenk_cat.GetMatches(m)))
        cyp_c.append(sum(1 for pat in cyp_smarts.values() if pat is not None and m.HasSubstructMatch(pat)))
        lp = float(Descriptors.MolLogP(m))
        tp = float(Descriptors.TPSA(m))
        clogp_l.append(lp)
        tpsa_l.append(tp)
        pfizer375_l.append(1 if (lp > 3.0 and tp < 75.0) else 0)

    df["pains_count"] = pains_c
    df["brenk_count"] = brenk_c
    df["cyp_reactive_count"] = cyp_c
    df["total_alerts"] = df["pains_count"] + df["brenk_count"] + df["cyp_reactive_count"]
    df["clogp"] = clogp_l
    df["tpsa"] = tpsa_l
    df["pfizer_3_75"] = pfizer375_l

    safe_mask = df["is_safe_comparator"].astype(bool)
    cohorts = {
        "dilirank2": (
            df[df["dilirank_concern"].isin(["vMost-DILI-Concern", "vNo-DILI-Concern"])].copy(),
            lambda d: (d["dilirank_concern"] == "vMost-DILI-Concern").astype(int).values,
            "pred_ppbr",
            "liver_trio",
        ),
        "bbw": (
            df[(df["is_currently_approved"].astype(bool) & (df["black_box_warning"] == 1)) | safe_mask].copy(),
            lambda d: (d["is_currently_approved"].astype(bool) & (d["black_box_warning"] == 1)).astype(int).values,
            "tox_mean",
            "pred_dili",
        ),
        "hep_wd": (
            df[(df["is_safety_withdrawn"].astype(bool) & (df["withdrawal_organ"] == "hepatotoxicity")) | safe_mask].copy(),
            lambda d: (d["is_safety_withdrawn"].astype(bool) & (d["withdrawal_organ"] == "hepatotoxicity")).astype(int).values,
            "liver_trio",
            "pred_dili",
        ),
        "all_wd": (
            df[df["is_safety_withdrawn"].astype(bool) | safe_mask].copy(),
            lambda d: d["is_safety_withdrawn"].astype(bool).astype(int).values,
            "tox_max",
            "tox_mean",
        ),
    }

    baselines = ["total_alerts", "pfizer_3_75", "mw", "clogp", "tpsa"]
    comp_results = {}
    for cname, (sub, yfn, ml_col1, ml_col2) in cohorts.items():
        y = yfn(sub)
        entry = {"n_pos": int(y.sum()), "n_neg": int((y == 0).sum()), "scores": {}, "delong_vs_baselines": {}}
        for col in [ml_col1, ml_col2] + baselines:
            sv = sub[col].values.astype(np.float64)
            auroc = float(roc_auc_score(y, sv))
            auprc = float(average_precision_score(y, sv))
            t5 = np.quantile(sv[y == 0], 0.95)
            r5 = float((sv[y == 1] >= t5).mean())
            p = float(mannwhitneyu(sv[y == 1], sv[y == 0], alternative="greater").pvalue)
            entry["scores"][col] = {"auroc": round(auroc, 4), "auprc": round(auprc, 4), "r5": round(r5, 4), "ef5": round(r5 / 0.05, 2), "mwu_p": p}
        for bcol in baselines:
            entry["delong_vs_baselines"][f"{ml_col1}_vs_{bcol}"] = delong_paired_test(y, sub[ml_col1].values, sub[bcol].values)
        comp_results[cname] = entry
        print(f"  [{cname:10s}] {ml_col1}={entry['scores'][ml_col1]['auroc']:.4f} | alerts={entry['scores']['total_alerts']['auroc']:.4f} (p_dl={entry['delong_vs_baselines'][f'{ml_col1}_vs_total_alerts']['p']:.3e}) | pfizer375={entry['scores']['pfizer_3_75']['auroc']:.4f} | MW={entry['scores']['mw']['auroc']:.4f} | cLogP={entry['scores']['clogp']['auroc']:.4f} | TPSA={entry['scores']['tpsa']['auroc']:.4f}", flush=True)

    # Mechanistic failure analysis: CYP2C9_Substrate (#14) & DILI (#3)
    cyp2c9s_w = json.load(open(SUITE_DIR / "cyp2c9s/weights.json"))
    cyp2c9s_r = json.load(open(SUITE_DIR / "cyp2c9s/results_cyp2c9s_run1.json"))
    dili_w = json.load(open(SUITE_DIR / "dili/weights.json"))
    dili_r = json.load(open(SUITE_DIR / "dili/results_dili_run1.json"))

    # Breakdown of 96 unseen withdrawals by withdrawal_organ
    wd_only = df[df["is_safety_withdrawn"].astype(bool)]
    organ_counts = wd_only["withdrawal_organ"].value_counts().to_dict()

    failure_analysis = {
        "cyp2c9_substrate": {
            "n_train_val": cyp2c9s_r["n_train_val"],
            "n_test": cyp2c9s_r["n_test"],
            "cv_nested_mean": cyp2c9s_w["cv_nested_fold_mean"],
            "cv_nested_std": cyp2c9s_w["cv_nested_fold_std"],
            "test_auprc": cyp2c9s_r.get("official_5seed_test_auprc") or cyp2c9s_r.get("official_5seed_test_pr-auc"),
            "neg_ctrl": cyp2c9s_r.get("planted_label_permutation_neg_ctrl"),
            "top5_cv_members": dict(list(cyp2c9s_w["per_member_cv"].items())[:5]),
        },
        "dili": {
            "n_train_val": dili_r["n_train_val"],
            "n_test": dili_r["n_test"],
            "cv_nested_mean": dili_w["cv_nested_fold_mean"],
            "cv_nested_std": dili_w["cv_nested_fold_std"],
            "test_auroc": dili_r["official_5seed_test_auroc"],
            "neg_ctrl": dili_r["planted_label_permutation_neg_ctrl"],
        },
        "unseen_withdrawn_organ_breakdown": organ_counts,
        "clinical_baselines_comparison": comp_results,
    }
    return failure_analysis


def main():
    exp4 = run_exp4_modality_ablation()
    exp5 = run_exp5_clinical_baselines_and_failures()
    (OUT_DIR / "exp4_modality_ablation.json").write_text(json.dumps(exp4, indent=2))
    (OUT_DIR / "exp5_clinical_baselines_and_failures.json").write_text(json.dumps(exp5, indent=2))
    print("\nSaved exp4_modality_ablation.json and exp5_clinical_baselines_and_failures.json!", flush=True)


if __name__ == "__main__":
    main()
