# Reviewer 2 Checklist

## Likely objections
1. The good result may be overfit to a recent window.
Response: we show the full sensitivity grid, explicitly report window dependence, and include matched-window climatology comparisons.

2. DMD may be rediscovering trivial seasonality.
Response: we compare against seasonal climatology and seasonal-naive baselines. The best 2020-2024 Hankel result still exceeds matched-window climatology (0.813 vs 0.328).

3. Exact DMD fails badly, so why trust Hankel DMD?
Response: the paper should present delay embedding as the key methodological step, not as a cosmetic extension. Exact DMD is a negative control showing that memoryless linear evolution is insufficient.

4. The result may depend too much on parameter tuning.
Response: report the entire 72-run grid, note that 19 configurations exceed mean R^2 0.15, and highlight that the top 10 configurations all stay close to an annual frequency.

5. Surveillance revisions and data provenance may undermine the result.
Response: document InfoDengue as the ingestion layer, state the coverage fractions, and add official frozen-series validation before submission.

6. Reconstruction skill is not forecasting skill.
Response: agree explicitly. Position the current manuscript as dynamical structure and synchrony analysis, with forecasting evaluation as future work unless we add rolling-origin tests.

## Claims to avoid
- Do not claim DMD is the best general dengue forecasting method.
- Do not claim phase ordering implies causality.
- Do not claim nationwide robustness without mentioning weaker full-window performance.
- Do not hide poor states such as RR, ES, and RJ.

## Claims that are currently defensible
- Hankel DMD recovers an annual-like mode close to 1 cycle/year.
- Delay embedding materially improves over exact DMD on the statewide panel.
- The recent-window Hankel configuration outperforms simple matched-window seasonal baselines.
- Cross-state phase structure is geographically organized and worth further epidemiological interpretation.

## Remaining pre-submission asks
- Add rolling-origin or held-out evaluation.
- Add at least one stronger non-DMD baseline.
- Validate historical aggregates against OpenDataSUS frozen series.
- Quantify uncertainty in phase ordering across specifications.
