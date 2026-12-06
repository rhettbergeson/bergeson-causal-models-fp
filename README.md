# The Causal Effect of Display Ad Exposure on Website Visits

Final project for ADSP 32029 Causal Models in Data Science (University of Chicago, Autumn 2026). Rhett Bergeson.

**Question:** what is the causal effect of seeing a display ad on the probability that a user visits the advertiser's website?

**Result:** about **21.5 percentage points** (95% CI 20.9 to 22.3 pp) for users who saw an ad, estimated from a randomized experiment in the Criteo Uplift Prediction dataset (v2.1) with covariate-adjusted two-stage least squares (2SLS). Standard observational methods (regression adjustment, IPW, AIPW, and double machine learning), applied without the experiment, remove most of the selection bias but still overstate the effect by 3.5 to 5.3 pp.

This repository reproduces every number, table, and figure in the report.

---

## Repository contents

```
bergeson-criteo-project.ipynb   The full analysis: one notebook, run top to bottom
src/
  helpers.py                    Balance (SMD), robust OLS, and 2SLS with robust standard errors
  engine.py                     Weighted re-implementation of the estimators, used for the bootstrap and refutation tests
data/                           The dataset goes here (not included; see "Data" below)
outputs/
  figures/                      Every figure the notebook saves
  tables/                       Saved results of the long-running steps, plus the final results tables
environment.yml                 Conda environment
requirements.txt                Pip requirements
```

## Setup

The analysis was run with Python 3.11.18, with packages from conda-forge. Create the environment with conda:

```bash
conda env create -f environment.yml
conda activate causal-models-fp
```

Or with pip, in a Python 3.11 virtual environment:

```bash
pip install -r requirements.txt
```

Or with [uv](https://docs.astral.sh/uv/), which also installs Python 3.11 if you don't have it:

```bash
uv venv --python 3.11
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

pip and uv install the same pinned versions from PyPI; the reported results used the conda-forge builds.

Key package versions used for the reported results:

| Package | Version |
|---|---|
| numpy | 2.4.6 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| scipy | 1.17.1 |
| statsmodels | 0.15.0 |
| linearmodels | 7.1 |
| doubleml | 0.11.4 |
| matplotlib | 3.11.2 |

The data have about 14 million rows. A full run, set up with uv from a fresh clone, worked on a machine with 32 GB of RAM.

## Data

The notebook uses the **Criteo Uplift Prediction dataset, v2.1** (13,979,592 rows), released by Criteo AI Lab with Diemert et al. (2018, 2021).

1. Download `criteo-research-uplift-v2.1.csv.gz` (about 300 MB) from [Hugging Face](https://huggingface.co/datasets/criteo/criteo-uplift).
2. Save it, still compressed, as `data/criteo-research-uplift-v2.1.csv.gz`. pandas reads the gzip file directly; no unzipping or preprocessing is needed.

The dataset is licensed CC BY-NC-SA 4.0. It is not included in this repository.

## Reproducing the results

1. Open `bergeson-criteo-project.ipynb` in Jupyter with the environment above, from the repository root (the notebook uses relative paths such as `data/` and `outputs/`).
2. Run **Kernel → Restart & Run All**.

By default the notebook **loads the saved results** in `outputs/tables/` for its long-running steps instead of recomputing them, so a full run takes about 15 minutes on a 32 GB machine. Everything else, including the 2SLS estimates, the propensity and outcome models, and the regression adjustment, IPW, and AIPW estimates, is recomputed on every run. All randomness uses fixed seeds (`SEED = 42`), so a rerun reproduces the saved results.

### Recomputing the long-running steps

Each long-running step has a rerun flag, all `False` by default. The Appendix A flags are in the Appendix A settings cell, `RERUN_DML_TRIM` and `RERUN_REFUTE` are in the 4.8 settings cell, and the rest are at the top of the cell they control. Set a flag to `True` to recompute that step. If a step's saved file is missing, the notebook recomputes it whatever the flag says.

| Flag | Section | What it recomputes | Saved to `outputs/tables/` |
|---|---|---|---|
| `RERUN_DML` | Appendix A.1 | First DML fit | `dml_results.csv` |
| `RERUN_TUNE` | Appendix A.2 | Learner search for DML (1M-user subsample) | `dml_tuning.csv`, `dml_tuning_leaf.csv` |
| `RERUN_DML_TUNED` | Appendix A.3 | DML refit with the tuned learners | `dml_results_tuned.csv` |
| `RERUN_DML_TRIM` | Appendix B.2 | DML under the alternative trimming rules | `dml_trim_none.csv`, `dml_trim_090.csv` |
| `RERUN_REFUTE` | Appendix B.3 | Refutation tests for naive, regression adjustment, IPW, and AIPW | `refutation_draws.csv` |
| `RERUN_DML_REFUTE` | Appendix B.3 | Refutation tests for DML | `dml_refute_placebo.csv`, `dml_refute_rcc.csv`, `dml_refute_subset.csv` |
| `RERUN_SENS` | Appendix B.5 | Benchmark refits for the sensitivity analysis | `aipw_sensitivity_bench.csv` |
| `RERUN_DML_CONV` | Appendix C | DML for conversions | `dml_conversion.csv` |
| `RERUN_DML_GROUPS` | Appendix D | DML within each e(X) group | `dml_group_1.csv` to `dml_group_5.csv` |

The three cluster bootstraps (200 replicates each) have no flag. Each saves replicates one at a time and resumes from where it stopped, so **delete the file to recompute it**:

| Section | Bootstrap | File |
|---|---|---|
| 4.8 | Main results (visits) | `bootstrap_draws.csv` |
| Appendix C | Conversions | `bootstrap_draws_conversion.csv` |
| Appendix D | e(X) groups | `bootstrap_draws_groups.csv` |

**Approximate run times:**
- Each DML fit: about 11 to 22 minutes on the full targeted group (less within the Appendix D groups). Recomputing every DML step means 8 full fits, 5 smaller fits within the Appendix D groups, and the learner search.
- Each bootstrap replicate: about 4 seconds for the main bootstrap, so about 15 minutes for 200.
- Sensitivity benchmarks (B.5): a few seconds each.
- Everything from scratch: several hours, almost all of it the DML fits.

Long-running cells print their progress, and every saved file is written as soon as its step finishes, so an interrupted run loses at most the step in progress.

## Where the report's figures and tables come from

[TODO before submission: confirm this table against the final report's figure and table numbers.]

| Report | Notebook section | File |
|---|---|---|
| Figure 1 | 2.5 | `outputs/figures/eda_1_design.png` |
| Figure 2 | 2.6 | `outputs/figures/eda_2_balance.png` |
| Figure 3 | 2.7 | `outputs/figures/eda_3_confounding.png` |
| Figure 4 | (not generated) | Causal diagram, drawn for the project proposal |
| Figure 5 | Section 5 (headline figure) | `outputs/figures/headline_visits.png` |
| Figure 6 | Appendix D | `outputs/figures/heterogeneity_by_ps_group.png` |
| Figure 7 | Appendix B.5 | `outputs/figures/aipw_sensitivity.png` |
| Table 1 | Appendix E | `outputs/tables/results_visits.csv` |

The notebook also saves propensity diagnostics (`ps_overlap.png`, `ps_calibration.png`), IPW weight diagnostics (`ipw_weights.png`), the balance plot after weighting (`balance_love_plot.png`), a version of the headline figure with every estimator (`results_headline.png`), and the conversion results (`results_conversion.csv`).

## Notebook structure

1. **Setup and helpers**
2. **The data and what it shows:** design, balance, and why a naive comparison misleads
3. **The effect of seeing an ad (the experiment):** ITT, first stage, both 2SLS estimates, and the diagnosis of a small assignment imbalance that makes covariate-adjusted 2SLS the primary estimate
4. **Can observational methods recover the effect?** Propensity model, trimming, regression adjustment, IPW, AIPW, and the comparison with the experimental estimate, with cluster-bootstrap CIs
5. **Conclusion:** findings, limitations, and future work

Appendices: **A** double machine learning, **B** robustness (gap uncertainty, trimming, refutation tests, weight truncation, sensitivity to unobserved confounding), **C** conversions, **D** effect heterogeneity by e(X) group, **E** full results tables.

## Reproducibility notes

- **Results may differ slightly with other package versions**, especially DoubleML and scikit-learn.
- **DML learners:** DML uses scikit-learn's `HistGradientBoostingClassifier`. LightGBM 4.4.0 was incompatible with scikit-learn 1.9.1.
- **DoubleML versions:** the name of DoubleML's propensity-clipping argument changed between versions. The notebook detects which one the installed version uses.
- **Saved results reflect the final run:** the files in `outputs/tables/` come from the final run of the notebook.

## References

- Diemert, E., Betlei, A., Renaudin, C., & Amini, M.-R. (2018). A Large Scale Benchmark for Uplift Modeling. *Proceedings of the AdKDD and TargetAd Workshop, KDD 2018.*
- Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R., Gregoir, T., & Rahier, T. (2021). A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling. arXiv:2111.10106.

## License

The code is released under the MIT License (see `LICENSE`). The dataset is not included and keeps Criteo's own license (CC BY-NC-SA 4.0).

## AI disclosure

Claude (Anthropic), Claude Opus 5.5 and Claude Fable 5.2, assisted with code, analysis, writing, and review for the notebook and report.
