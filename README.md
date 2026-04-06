# Dengue DMD Quickstart

This repo now has two runnable pipelines for testing whether Dynamic Mode Decomposition (DMD) is a plausible paper direction for Brazilian dengue dynamics.

## Pipelines

### 1. Capital proxy quickstart

Fast screening run using the 27 Brazilian state capitals as a transparent proxy panel.

```powershell
python scripts/run_quickstart.py --start-year 2015 --end-year 2024 --rank 8
```

Outputs:

- `reports/quickstart_summary.md`
- `reports/figures/eigenvalue_spectrum.png`
- `reports/figures/annual_mode_phase.png`
- `reports/figures/reconstruction_examples.png`
- `reports/state_fit_metrics.csv`

### 2. Statewide municipality aggregation plus Hankel DMD

Stronger run that:

1. fetches the official IBGE municipality roster,
2. pulls InfoDengue municipality series,
3. aggregates municipalities to weekly state-level incidence,
4. compares plain exact DMD against delay-embedded Hankel DMD.

```powershell
python scripts/run_state_pipeline.py --start-year 2015 --end-year 2024 --rank 12 --delays 26 --workers 16
```

Helpful debug run on a small subset first:

```powershell
python scripts/run_state_pipeline.py --ufs RJ SP CE AM --start-year 2015 --end-year 2024 --rank 12 --delays 26 --workers 8
```

Key outputs:

- `reports/state_pipeline_summary.md`
- `reports/state_method_metrics.csv`
- `reports/state_hankel_phase.csv`
- `reports/state_macroregion_phase.csv`
- `reports/figures/state_exact_vs_hankel_spectrum.png`
- `reports/figures/state_fit_gain.png`
- `reports/figures/state_hankel_phase.png`
- `reports/figures/state_reconstruction_examples.png`

## Notes

- The public `info.dengue.mat.br` endpoint is municipality-centric, so the statewide script builds state incidence by aggregation rather than relying on a hidden state endpoint.
- The statewide script caches per-state aggregation outputs in `data/interim/state_aggregates/` so reruns can resume cheaply.
- `data/raw/`, `data/interim/`, `data/processed/`, and `reports/` are ignored in git because the fetched data can get large.

## Current recommendation

Use the capital quickstart to see if the annual mode and phase ordering look interesting at all. If they do, move immediately to the statewide Hankel run and judge the idea on:

- whether the annual mode remains stable,
- whether phase ordering is geographically coherent,
- whether Hankel embedding improves reconstruction over plain exact DMD.

### 3. Paper-readiness sweep and baselines

Runs a local sensitivity grid on the cached statewide panel and compares DMD against simple seasonal baselines.

```powershell
python scripts/run_paper_readiness.py
```

Key outputs:

- `reports/paper_readiness_summary.md`
- `reports/paper_readiness_addendum.md`
- `reports/paper_outline.md`
- `reports/sensitivity_grid_results.csv`
- `reports/baseline_comparison.csv`
- `reports/figures/sensitivity_heatmap.png`
- `reports/figures/baseline_comparison.png`

### 4. Manuscript package

Builds a draftable manuscript folder from the cached analysis outputs, including tables, figure captions, a paper skeleton, and a reviewer-2 checklist.

```powershell
python scripts/build_manuscript_package.py
```

Key outputs:

- `manuscript/draft.md`
- `manuscript/reviewer2_checklist.md`
- `manuscript/figure_captions.md`
- `manuscript/tables/table_1_model_comparison.md`
- `manuscript/tables/table_2_top_sensitivity_configs.md`
- `manuscript/tables/table_3_state_extremes.md`
- `manuscript/tables/table_4_macroregion_phase.md`

### 5. Submission-strengthening analyses

Adds five paper-strengthening layers on top of the statewide pipeline:

1. frozen Ministry/OpenDataSUS validation against the InfoDengue-derived statewide panel,
2. rolling-origin one-step-ahead evaluation against stronger seasonal baselines,
3. phase-robustness checks across high-performing Hankel specifications,
4. permutation-based spatial dependence and distance-decay tests for the phase field,
5. annual-frequency SPOD as a frequency-domain cross-check with state-level phase intervals.

```powershell
python scripts/run_submission_strengthening.py
```

Key outputs:

- `reports/submission_strengthening_summary.md`
- `reports/rolling_forecast_metrics.csv`
- `reports/official_validation_weekly_metrics.csv`
- `reports/official_validation_annual_compare.csv`
- `reports/phase_robustness_summary.csv`
- `reports/spatial_inference_summary.csv`
- `reports/spatial_distance_decay_pairs.csv`
- `reports/spatial_moran_scatter.csv`
- `reports/spod_phase_comparison_summary.csv`
- `reports/spod_annual_mode_state_summary.csv`
- `reports/figures/rolling_forecast_comparison.png`
- `reports/figures/official_validation_weekly_state_corr.png`
- `reports/figures/official_validation_annual_scatter.png`
- `reports/figures/phase_robustness.png`
- `reports/figures/spatial_dependence.png`
- `reports/figures/spod_phase_comparison.png`

