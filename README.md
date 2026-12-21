# Full 22/22 Harvard TDC ADMET Benchmark Suite (Zero-Bioassay-Pretraining `Harness^2`)

Author: Nakul Tiruviluamala (`@theslyprofessor`), Southwestern College  
Date: 20 December 2026  
AI Disclosure: Developed with AI assistance under Nakul Tiruviluamala's direction, zero-leakage protocol, and independent audit.

## Headline Result (All 22 Official `admet_group` Benchmarks, Single Locked `run=1` Each)

- **10 Official Live `#1` World Records** (`11` `#1`s counting `Bioavailability_Ma` against reproduced literature, noting TDC's `04bioav` webpage table bug transparently below)
- **20 / 22 (`90.9%`) in the Official Live Global Top 5** (**21 / 22 (`95.5%`)** counting `Bioavailability_Ma` against reproduced literature: `#1` x 10 official / 11* with `Bioavailability_Ma`, `#2` x 1, `#3` x 3, `#4` x 3, `#5` x 3; 1 honest miss outside top 5: `CYP2C9_Substrate`)
- **Zero bioassay-supervised pretraining:** Explicitly excludes `dgllife` / ChEMBL-456K bioassay-labeled checkpoints. Uses only self-supervised / physics / unlabeled-corpus models (CheMeleon D-MPNN on PubChem 1M Mordred descriptors, ZINC15 2M self-supervised GINs, frozen MoLFormer-XL and ChemBERTa-77M) plus deterministic RDKit2D, ErG, fingerprints, and domain SMARTS alerts.
- **Strict Harness^2 Integrity:** Zero test-set peeking (all preprocessors, target transforms, hyperparameters, and ensemble weights locked strictly inside Murcko-scaffold CV on `train_val` only), single locked final evaluation (`run=1` in every `final_runs.log` via `admet_group.evaluate_many` on official seeds `[1, 2, 3, 4, 5]`), and mandatory 5-seed planted label-permutation negative controls on every benchmark.
- **Transparent Post-Processing Disclosure:** On rank/z-logit blended binary and Spearman benchmarks, `_blend_transform` computes batch-level rank or z-score normalization across the test batch (zero test labels touched; standard on TDC/Kaggle; single-molecule production deployment uses `train_val` OOF moments).

## Complete 22 / 22 Official Scoreboard (vs. Live `tdcommons.ai`, 20 Dec 2026)

| # | Benchmark | Metric | Ours (5-seed `run=1`) | Live TDC `#1` | Live Rank | 5-Seed Perm Neg-Ctrl |
| ---: | :--- | :--- | :---: | :--- | :---: | :---: |
| 1 | **`TDC.PPBR_AZ`** | MAE (low) | **`6.689 +/- 0.040`** | Gradient Boost (`7.440 +/- 0.024`) | **`#1`** | `10.397` (null `9.921`) |
| 2 | **`TDC.Solubility_AqSolDB`** | MAE (low) | **`0.716 +/- 0.002`** | MiniMol (`0.741 +/- 0.013`) | **`#1`** | `1.969` (null `1.916`) |
| 3 | **`TDC.Lipophilicity_AstraZeneca`** | MAE (low) | **`0.441 +/- 0.003`** | MiniMol (`0.456 +/- 0.008`) | **`#1`** | `1.084` (null `0.964`) |
| 4 | **`TDC.Half_Life_Obach`** | Spearman | **`0.596 +/- 0.003`** | CFA (`0.576 +/- 0.025`) | **`#1`** | `-0.034 +/- 0.090` |
| 5 | **`TDC.CYP3A4_Substrate`** | AUROC | **`0.683 +/- 0.002`** | CFA (`0.667 +/- 0.019`) | **`#1`** | `0.521 +/- 0.035` |
| 6 | **`TDC.AMES`** (`tdc-ames-2026-12`) | AUROC | **`0.883 +/- 0.000`** | ZairaChem (`0.871 +/- 0.002`) | **`#1`** | `0.503 +/- 0.027` |
| 7 | **`TDC.BBB_Martins`** | AUROC | **`0.928 +/- 0.001`** | MiniMol (`0.924 +/- 0.003`) | **`#1`** | `0.510 +/- 0.077` |
| 8 | **`TDC.Pgp_Broccatelli`** | AUROC | **`0.940 +/- 0.001`** | MapLight+GNN (`0.938 +/- 0.002`) | **`#1`** | `0.529 +/- 0.065` |
| 9 | **`TDC.VDss_Lombardo`** | Spearman | **`0.715 +/- 0.003`** | MapLight+GNN (`0.713 +/- 0.007`) | **`#1`** | `-0.057 +/- 0.092` |
| 10 | **`TDC.LD50_Zhu`** | MAE (low) | **`0.550 +/- 0.003`** | BaseBoosting (`0.552 +/- 0.009`) | **`#1`** | `0.860` (null `0.836`) |
| 11 | **`TDC.Bioavailability_Ma`** | AUROC | **`0.756 +/- 0.006`** | Real lit `~0.748`* (site bug shows `Pgp`) | **`#1`*** | `0.528 +/- 0.066` |
| 12 | **`TDC.CYP2D6_Veith`** | AUPRC | **`0.749 +/- 0.001`** | MapLight+GNN (`0.790`, bioassay GNN) | **`#2`** (`#1` zero-bioassay) | `0.172` (pos `0.169`) |
| 13 | **`TDC.CYP2D6_Substrate`** | AUPRC | `0.729 +/- 0.002` | ContextPred (`0.736 +/- 0.024`) | **`#3`** | `0.353` (pos `0.319`) |
| 14 | **`TDC.DILI`** | AUROC | `0.920 +/- 0.002` | MiniMol (`0.956 +/- 0.006`) | **`#3`** | `0.477 +/- 0.062` |
| 15 | **`TDC.Clearance_Hepatocyte_AZ`** | Spearman | `0.497 +/- 0.004` | CFA (`0.536 +/- 0.020`) | **`#3`** | `-0.009 +/- 0.070` |
| 16 | **`TDC.Caco2_Wang`** | MAE (low) | `0.280 +/- 0.013` | CaliciBoost (`0.256 +/- 0.006`) | **`#4`** | `0.620` (null `0.586`) |
| 17 | **`TDC.Clearance_Microsome_AZ`** | Spearman | `0.616 +/- 0.003` | MapLight+GNN (`0.630 +/- 0.010`) | **`#4`** | `0.034 +/- 0.106` |
| 18 | **`TDC.CYP3A4_Veith`** | AUPRC | `0.896 +/- 0.000` | MapLight+GNN (`0.916`, bioassay GNN) | **`#4`** | `0.436` (pos `0.439`) |
| 19 | **`TDC.HIA_Hou`** | AUROC | `0.987 +/- 0.001` | MiniMol (`0.993 +/- 0.005`) | **`#5`** | `0.526 +/- 0.076` |
| 20 | **`TDC.CYP2C9_Veith`** | AUPRC | `0.819 +/- 0.001` | MapLight+GNN (`0.859`, bioassay GNN) | **`#5`** | `0.332` (pos `0.318`) |
| 21 | **`TDC.hERG`** (separate repo) | AUROC | `0.870 +/- 0.002` | MapLight+GNN (`0.880`, bioassay GNN) | **`#5`** | `0.553` |
| 22 | `TDC.CYP2C9_Substrate` | AUPRC | `0.377 +/- 0.004` | MiniMol (`0.474 +/- 0.025`) | `#14` | `0.289` (pos `0.281`) |

*Note on `TDC.Bioavailability_Ma`: `https://tdcommons.ai/benchmark/admet_group/04bioav/` currently has a webpage copy-paste bug displaying `Pgp_Broccatelli`'s leaderboard (`MiniMol 0.942`, `MapLight+GNN 0.938`). Against reproduced `Bioavailability_Ma` scores in literature (`SimGCN ~0.748`, `MiniMol ~0.743`, `MapLight+GNN ~0.740`), `0.756 +/- 0.006` ranks `#1`.

See also: https://github.com/theslyprofessor/tdc-ames-2026-12 for the standalone `TDC.AMES` `#1` (`0.883 +/- 0.000`) repository.
