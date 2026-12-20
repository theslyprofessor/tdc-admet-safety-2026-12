# Harvard TDC ADMET Drug-Safety Benchmark Suite (Harness^2 Zero-Leakage Protocol)

Multi-view, strictly zero-leakage, zero-bioassay-pretraining evaluation across four official Harvard Therapeutics Data Commons (TDC) ADMET binary classification benchmarks (`admet_group`, official Murcko-scaffold split, 5-seed `admet_group.evaluate_many`).

## Summary vs. Live TDC Leaderboards

Live leaderboard reference values retrieved from `https://tdcommons.ai/benchmark/admet_group/` on 2026-12-20.

| Benchmark | N (train_val / test) | Metric | Live TDC #1 | Live TDC #2 | Nested Scaffold CV (2x5-fold) | Ours (5-seed `evaluate_many`, run=1) | Delta vs. Live #1 | Live Rank | Neg-Control (5-seed Label Perm) |
| --- | ---: | --- | --- | --- | --- | --- | ---: | --- | --- |
| `TDC.Pgp_Broccatelli` | 1,212 (973 / 245) | AUROC | `MapLight + GNN` (`0.938 +/- 0.002`) | `ZairaChem` (`0.935 +/- 0.006`) | `0.9392 +/- 0.0190` | **`0.940 +/- 0.001`** | **+0.002** | **#1** | `0.529 +/- 0.065` |
| `TDC.BBB_Martins` | 1,975 (1,624 / 406) | AUROC | `MiniMol` (`0.924 +/- 0.003`) | `CFA` (`0.920 +/- 0.006`) | `0.9221 +/- 0.0258` | **`0.928 +/- 0.001`** | **+0.004** | **#1** | `0.510 +/- 0.077` |
| `TDC.CYP3A4_Substrate_CarbonMangels` | 667 (535 / 135) | AUROC | `CFA` (`0.667 +/- 0.019`) | `MiniMol` (`0.663 +/- 0.008`) | `0.6941 +/- 0.0275` | **`0.683 +/- 0.002`** | **+0.016** | **#1** | `0.521 +/- 0.035` |
| `TDC.DILI` | 475 (379 / 96) | AUROC | `MiniMol` (`0.956 +/- 0.006`) | `ZairaChem` (`0.925 +/- 0.005`) | `0.8791 +/- 0.0330` | `0.920 +/- 0.002` | -0.036 | #3 | `0.477 +/- 0.062` |

Note on `TDC.DILI`: `MiniMol` uses multi-task bioassay pretraining across 3,300+ biological assays, whereas every model in this suite strictly excludes bioassay-supervised pretraining. Our `0.920 +/- 0.002` beats `AttrMasking` (`0.919`), `CFA` (`0.919`), `MapLight + GNN` (`0.917`), `SimGCN` (`0.909`), `ADMETrix` (`0.906`), and `Chemprop` (`0.899`).

## Strict Harness^2 Integrity Guarantees

1. **Zero bioassay-supervised pretraining:** Only unlabeled-corpus / deterministic-physics foundation backbones are used:
   - `CheMeleon` Foundation D-MPNN (PubChem 1M Mordred descriptors, Zenodo 15426600)
   - `snap-stanford/pretrain-gnns` ZINC15 2M purely self-supervised GINs (`contextpred`, `masking`, `edgepred`, `infomax`)
   - Frozen `ibm/MoLFormer-XL-both-10pct`, `DeepChem/ChemBERTa-77M-MTR`, and `DeepChem/ChemBERTa-77M-MLM`
   - Deterministic per-molecule RDKit2D, ErG, Gobbi 2D pharmacophore, multi-scale count/binary fingerprints (Morgan r=1/2/3, Feature-Morgan, Avalon, MACCS, AtomPair, TopologicalTorsion, RDKitFP), and domain-specific SMARTS structural alerts / physicochemical rules (`core/domain_alerts.py`).
2. **Zero test-set peeking:** All featurization caching for CV (`cache_tv.npz`, `cache_tv_gnn.npz`), all preprocessing (median imputer, variance mask, `QuantileTransformer`, `StandardScaler`, `PCA`, `TruncatedSVD`), all 22-model benchmarking, and all ensemble selection (`greedy` vs. `family5` across `rank` and `zlogit`) are performed strictly inside 2x5-fold Murcko-scaffold CV on `train_val` ONLY.
3. **Single locked final evaluation (`run=1`):** Each benchmark locks its ensemble weights in `<bench>/weights.json` prior to touching the test split, runs `admet_group.evaluate_many` once on official seeds `[1, 2, 3, 4, 5]`, appends to `<bench>/final_runs.log` (never overwritten), and saves `<bench>/results_<bench>_run1.json`.
4. **Mandatory 5-seed planted label-permutation negative control:** On every benchmark, training labels are randomly permuted across 5 independent seeds and evaluated through the identical pipeline; all 4 benchmarks score at chance (`0.477` to `0.529`), confirming zero data leakage.

## Locked Ensembles (Selected via Strict Nested 5-Fold Scaffold CV)

On all four benchmarks, diversity-regularized 5-family equal-weight ensembling (`family5`: top-1 CV model from each of 5 distinct model families) outperformed Caruana greedy forward selection on strict nested 5-fold Murcko-scaffold CV:

- **`TDC.Pgp_Broccatelli`** (`family5_zlogit`): `rf_maplight_gnn`, `xgb_multi_gnn`, `svc_ruzicka_fp`, `svc_hybrid_lap`, `ft_chemeleon_reg` (0.20 each).
- **`TDC.BBB_Martins`** (`family5_rank`): `svc_hybrid_c5`, `et_maplight_gnn`, `svc_ruzicka_fp`, `cb_multi_all`, `ft_chemeleon_reg` (0.20 each).
- **`TDC.CYP3A4_Substrate_CarbonMangels`** (`family5_zlogit`): `lgbm_multi_gnn`, `rf_maplight_gnn`, `svc_desc_lap`, `ft_chemeleon_reg`, `svc_hybrid_all` (0.20 each).
- **`TDC.DILI`** (`family5_rank`): `svc_hybrid_c5`, `et_maplight_gnn`, `svc_ruzicka_fp`, `ft_chemeleon_reg`, `lgbm_multi_gnn` (0.20 each).

## Directory Structure

- `core/domain_alerts.py`: Domain-specific deterministic per-molecule SMARTS alerts and physicochemical rules (DILI Rule-of-Two + reactive metabolites, P-gp Rule-of-4 + amphiphilic basic scaffolds, BBB Pfizer CNS MPO + Clark/Kelder rules, CYP3A4 metabolic soft spots).
- `core/cv_utils.py`: Deterministic Murcko-scaffold CV splitter, fit-on-train preprocessor, fast Ruzicka/Tanimoto/RBF/Laplacian kernels.
- `core/featurize.py`: Per-molecule deterministic RDKit + transformer + zero-bioassay GNN featurizer.
- `core/models.py`: 22-model multi-family suite (8 precomputed kernel SVMs, 2 L2 linear models, 5 GBDTs, 3 bagged tree models, residual tabular MLP, CheMeleon fine-tuning, ZINC15 ContextPred & AttrMasking GIN fine-tuning).
- `core/run_benchmark.py`: Unified `featurize` / `cv` / `select` / `final` runner.
- `run.sh`: Reproducible launcher wrapper with macOS OpenMP (`libomp.dylib`), `certifi` SSL, `HF_HUB_DISABLE_XET=1`, and `FORCE_CPU=1`.
- `dili/`, `pgp/`, `bbb/`, `cyp3a4s/`: Per-benchmark `weights.json`, `final_runs.log`, `results_<bench>_run1.json`, and cached OOF/feature arrays.
