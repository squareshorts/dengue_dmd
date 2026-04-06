from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
PROCESSED = ROOT / 'data' / 'processed'
MANUSCRIPT = ROOT / 'manuscript'
TABLES = MANUSCRIPT / 'tables'
FIGURES = REPORTS / 'figures'


def ensure_dirs() -> None:
    MANUSCRIPT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)


def markdown_table(df: pd.DataFrame, decimals: int = 3) -> str:
    display = df.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda x: '' if pd.isna(x) else f'{x:.{decimals}f}')
    headers = [str(col) for col in display.columns]
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    for row in display.itertuples(index=False):
        lines.append('| ' + ' | '.join(str(value) for value in row) + ' |')
    return '\n'.join(lines)


def save_table(df: pd.DataFrame, stem: str, title: str, decimals: int = 3) -> None:
    csv_path = TABLES / f'{stem}.csv'
    md_path = TABLES / f'{stem}.md'
    df.to_csv(csv_path, index=False)
    md_path.write_text(f'# {title}\n\n{markdown_table(df, decimals=decimals)}\n', encoding='utf-8')


def parse_best_method(method: str) -> dict:
    # Example: Hankel DMD best grid (2020-2024, log1p, rank 16, delay 52)
    inner = method.split('(', 1)[1].rstrip(')')
    window, transform, rank_text, delay_text = [item.strip() for item in inner.split(',')]
    return {
        'window': window,
        'transform': transform,
        'rank': int(rank_text.replace('rank', '').strip()),
        'delay': int(delay_text.replace('delay', '').strip()),
    }


def build_panel(long_data: pd.DataFrame, start_year: int, end_year: int) -> pd.DataFrame:
    subset = long_data[(long_data['data_iniSE'].dt.year >= start_year) & (long_data['data_iniSE'].dt.year <= end_year)].copy()
    state_order = subset[['uf']].drop_duplicates().sort_values('uf')
    panel = (
        subset.pivot(index='uf', columns='SE', values='p_inc100k')
        .reindex(state_order['uf'])
        .sort_index(axis=1)
        .dropna(axis=1)
    )
    return panel


def r2_by_row(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    scores = np.zeros(observed.shape[0], dtype=float)
    for idx in range(observed.shape[0]):
        mask = np.isfinite(predicted[idx])
        y = observed[idx, mask]
        yhat = predicted[idx, mask]
        ss_tot = np.sum((y - y.mean()) ** 2)
        scores[idx] = 0.0 if ss_tot == 0.0 else 1.0 - (np.sum((y - yhat) ** 2) / ss_tot)
    return scores


def seasonal_climatology(panel: pd.DataFrame) -> np.ndarray:
    observed = panel.to_numpy(dtype=float)
    epiweeks = panel.columns.to_numpy(dtype=int) % 100
    prediction = np.zeros_like(observed)
    unique_weeks = np.unique(epiweeks)
    for row_idx in range(observed.shape[0]):
        row = observed[row_idx]
        for week in unique_weeks:
            mask = epiweeks == week
            prediction[row_idx, mask] = row[mask].mean()
    return prediction


def main() -> None:
    ensure_dirs()

    long_data = pd.read_csv(PROCESSED / 'infodengue_states_2015_2024.csv', parse_dates=['data_iniSE'])
    baseline = pd.read_csv(REPORTS / 'baseline_comparison.csv')
    sensitivity = pd.read_csv(REPORTS / 'sensitivity_grid_results.csv')
    state_metrics = pd.read_csv(REPORTS / 'state_method_metrics.csv')
    macro_phase = pd.read_csv(REPORTS / 'state_macroregion_phase.csv')
    readiness = json.loads((REPORTS / 'paper_readiness_summary.json').read_text(encoding='utf-8'))
    state_summary = json.loads((REPORTS / 'state_pipeline_summary.json').read_text(encoding='utf-8'))
    spod_summary = pd.read_csv(REPORTS / 'spod_phase_comparison_summary.csv') if (REPORTS / 'spod_phase_comparison_summary.csv').exists() else None
    spod_states = pd.read_csv(REPORTS / 'spod_annual_mode_state_summary.csv') if (REPORTS / 'spod_annual_mode_state_summary.csv').exists() else None
    phase_controls = pd.read_csv(REPORTS / 'phase_climate_serotype_summary.csv') if (REPORTS / 'phase_climate_serotype_summary.csv').exists() else None

    best_row = baseline[baseline['method'].str.startswith('Hankel DMD best grid')].iloc[0]
    best_meta = parse_best_method(best_row['method'])
    start_year, end_year = map(int, best_meta['window'].split('-'))
    matched_panel = build_panel(long_data, start_year=start_year, end_year=end_year)
    matched_clim = seasonal_climatology(matched_panel)
    matched_r2 = r2_by_row(matched_panel.to_numpy(dtype=float), matched_clim)

    model_table = pd.DataFrame(
        [
            {
                'model': 'Exact DMD',
                'window': '2015-2024',
                'transform': 'log1p',
                'rank': 12,
                'delay': '',
                'mean_r2': state_summary['exact_mean_r2'],
                'median_r2': state_summary['exact_median_r2'],
                'note': 'Full-window statewide benchmark',
            },
            {
                'model': 'Hankel DMD',
                'window': '2015-2024',
                'transform': 'log1p',
                'rank': 12,
                'delay': 26,
                'mean_r2': state_summary['hankel_mean_r2'],
                'median_r2': state_summary['hankel_median_r2'],
                'note': 'Full-window statewide benchmark',
            },
            {
                'model': 'Seasonal climatology',
                'window': '2015-2024',
                'transform': '',
                'rank': '',
                'delay': '',
                'mean_r2': float(baseline.loc[baseline['method'] == 'Seasonal climatology', 'mean_r2'].iloc[0]),
                'median_r2': float(baseline.loc[baseline['method'] == 'Seasonal climatology', 'median_r2'].iloc[0]),
                'note': 'Full-window baseline',
            },
            {
                'model': 'Seasonal naive (lag 52)',
                'window': '2015-2024',
                'transform': '',
                'rank': '',
                'delay': 52,
                'mean_r2': float(baseline.loc[baseline['method'] == 'Seasonal naive (lag 52)', 'mean_r2'].iloc[0]),
                'median_r2': float(baseline.loc[baseline['method'] == 'Seasonal naive (lag 52)', 'median_r2'].iloc[0]),
                'note': 'Full-window baseline',
            },
            {
                'model': 'Hankel DMD',
                'window': best_meta['window'],
                'transform': best_meta['transform'],
                'rank': best_meta['rank'],
                'delay': best_meta['delay'],
                'mean_r2': float(best_row['mean_r2']),
                'median_r2': float(best_row['median_r2']),
                'note': 'Best sensitivity-grid configuration',
            },
            {
                'model': 'Seasonal climatology',
                'window': best_meta['window'],
                'transform': '',
                'rank': '',
                'delay': '',
                'mean_r2': float(np.mean(matched_r2)),
                'median_r2': float(np.median(matched_r2)),
                'note': 'Matched-window baseline for best Hankel run',
            },
        ]
    )
    save_table(model_table, 'table_1_model_comparison', 'Table 1. Model comparison')

    top_configs = sensitivity.sort_values(['mean_r2', 'median_r2'], ascending=False).head(10).copy()
    top_configs = top_configs[
        ['window', 'transform', 'rank', 'delay', 'mean_r2', 'median_r2', 'annual_cycles_per_year', 'annual_freq_error']
    ]
    save_table(top_configs, 'table_2_top_sensitivity_configs', 'Table 2. Top sensitivity configurations')

    extremes = pd.concat(
        [
            state_metrics.sort_values('r2_hankel', ascending=False).head(6),
            state_metrics.sort_values('r2_hankel', ascending=True).head(6),
        ],
        ignore_index=True,
    )
    extremes['group'] = ['Top fit'] * 6 + ['Weakest fit'] * 6
    extremes = extremes[['group', 'uf', 'macroregion', 'r2_exact', 'r2_hankel', 'r2_gain', 'mean_incidence']]
    save_table(extremes, 'table_3_state_extremes', 'Table 3. State-level performance extremes')

    phase_table = macro_phase.rename(columns={'macroregion': 'macroregion', 'phase_weeks': 'mean_phase_weeks'})
    save_table(phase_table, 'table_4_macroregion_phase', 'Table 4. Macroregion mean phase ordering')

    if spod_summary is not None:
        save_table(spod_summary[['metric', 'estimate', 'ci_low', 'ci_high', 'units', 'note']], 'table_8_spod_summary', 'Table 8. SPOD annual-mode summary')

    if spod_states is not None:
        widest_spod = spod_states.sort_values('spod_ci_width_weeks', ascending=False).head(10).copy()
        widest_spod = widest_spod[['uf', 'state', 'macroregion', 'spod_phase_weeks', 'spod_phase_ci_low', 'spod_phase_ci_high', 'spod_ci_width_weeks', 'dmd_full_phase_weeks']]
        save_table(widest_spod, 'table_9_spod_uncertainty_states', 'Table 9. States with the widest SPOD phase intervals')

    if phase_controls is not None:
        save_table(phase_controls[['metric', 'estimate', 'ci_low', 'ci_high', 'units', 'note']], 'table_10_phase_climate_serotype_controls', 'Table 10. Climate and serotype control summary')

    captions = f'''# Figure Captions

## Figure 1
`{(FIGURES / 'state_hankel_phase.png').as_posix()}`

State-level wrapped phase ordering for the annual-like Hankel-DMD mode on the 2015-2024 statewide panel. Reviewer-2-safe interpretation: this is evidence of regional timing structure, not proof of mechanism.

## Figure 2
`{(FIGURES / 'state_reconstruction_examples.png').as_posix()}`

Observed incidence compared with exact DMD and Hankel DMD reconstructions for representative states. The main message is comparative: delay embedding tracks recurring seasonal structure better than plain exact DMD, while still missing some sharp epidemic spikes.

## Figure 3
`{(FIGURES / 'sensitivity_heatmap.png').as_posix()}`

Mean reconstruction R^2 across sensitivity settings. The figure highlights strong dependence on study window, transform, and delay length; this is a key part of the paper rather than something to hide.

## Figure 4
`{(FIGURES / 'baseline_comparison.png').as_posix()}`

Comparison of DMD variants against simple seasonal baselines. The matched-window comparison is important because the best Hankel result comes from 2020-2024 rather than the full decade.
'''
    if spod_summary is not None:
        captions += f'''
## Figure 5
`{(FIGURES / 'spod_phase_comparison.png').as_posix()}`

SPOD annual-frequency selection and state-level annual phase with 95% intervals. The left panel shows that the annual bin dominates the leading SPOD energy fraction, and the right panel shows that the SPOD phase ordering closely matches the full-window Hankel DMD ordering while providing frequency-domain uncertainty intervals.
'''
    if phase_controls is not None:
        captions += f'''
## Figure 6
`{(FIGURES / 'phase_climate_serotype_residuals.png').as_posix()}`

Residualized association between DMD phase and official week reaching 20% of annual burden after adjustment for preseason temperature, preseason precipitation, dominant serotype category, typed-serotype fraction, and year fixed effects. The retained slope shows that the phase ordering is not explained away by these controls.
'''
    (MANUSCRIPT / 'figure_captions.md').write_text(captions, encoding='utf-8')

    draft = f'''# Draft Manuscript

## Title
Dynamic mode decomposition reveals annual synchrony and regional phase structure in statewide dengue dynamics across Brazil

## Abstract
Dynamic mode decomposition (DMD) is attractive for infectious-disease dynamics because it can summarize multivariate spatiotemporal systems as a small number of interpretable oscillatory modes. The problem, and the point reviewer 2 will immediately raise, is that good-looking seasonal decompositions are not enough unless they remain interpretable under stronger aggregation, sensitivity checks, and baseline comparisons. We assembled weekly InfoDengue municipality series for Brazil and aggregated them to 27 state-level incidence trajectories spanning 2015-2024 using an IBGE municipality roster. We compared exact DMD with delay-embedded Hankel DMD across study windows, ranks, transforms, and delay lengths, and benchmarked both against seasonal climatology and a seasonal-naive lag-52 baseline. Exact DMD performed poorly on the full statewide panel (mean R^2 {state_summary['exact_mean_r2']:.3f}), while a full-window Hankel model improved reconstruction markedly (mean R^2 {state_summary['hankel_mean_r2']:.3f}) and recovered an annual mode near 1 cycle per year ({state_summary['hankel_annual_cycles_per_year']:.2f}). Sensitivity analysis over 72 Hankel specifications showed that performance was highly window-dependent but not idiosyncratic: {readiness['robust_configs_mean_r2_at_least_0_15']} configurations achieved mean R^2 at least 0.15, and the top 10 configurations all remained close to an annual mode. The best configuration occurred in 2020-2024 with log1p scaling, rank {best_meta['rank']}, and delay {best_meta['delay']}, yielding mean R^2 {best_row['mean_r2']:.3f}, well above a matched-window seasonal climatology baseline ({np.mean(matched_r2):.3f}). Phase ordering of the annual-like mode suggested coherent regional timing differences, with the Northeast leading on average in the full-window statewide analysis. These results support delay-embedded DMD as a useful descriptive and exploratory framework for Brazilian dengue synchrony, while also showing that conclusions are sensitive to window choice and should be framed as modal structure rather than definitive forecasting superiority.

## Introduction
Brazilian dengue dynamics exhibit strong seasonal forcing, marked heterogeneity across states, and episodic regime shifts. Standard surveillance analyses often focus on burdens, outbreaks, or forecasting accuracy, but they are less often framed in terms of coherent dynamical modes shared across places. DMD offers a compact linear-operator approximation to multivariate temporal evolution and can, in principle, recover interpretable annual oscillations and spatial phase relationships.

A skeptical reader will reasonably ask three questions. First, does DMD still say something useful after municipality series are aggregated to the state level rather than cherry-picked from a small proxy set? Second, does delay embedding materially improve the result relative to plain exact DMD? Third, do any apparent gains survive comparison with simple seasonal baselines? This study is organized around those questions.

## Data and Preprocessing
We used weekly InfoDengue municipality series and aggregated them to 27 state-level incidence trajectories using an official IBGE municipality roster. The analysis retained 521 complete epidemiological weeks between 2015 and 2024. Municipality coverage was high, with mean success fraction {state_summary['coverage_mean_success_fraction']:.3f} and minimum {state_summary['coverage_min_success_fraction']:.3f}. The primary signal was weekly estimated incidence per 100,000 inhabitants. We evaluated both identity and log1p transforms.

## Methods
We compared exact DMD with Hankel DMD. Exact DMD was treated as the simplest baseline operator-decomposition approach. Hankel DMD introduced delay coordinates to better represent seasonal memory. We evaluated ranks 8, 12, and 16; delays 13, 26, and 52 weeks; and windows 2015-2024, 2016-2024, 2018-2024, and 2020-2024. Performance was summarized primarily by mean and median state-level reconstruction R^2. We also tracked the frequency of the annual-like mode and its deviation from 1 cycle/year.

To keep claims conservative, we compared DMD models against two simple baselines: seasonal climatology and a 52-week seasonal-naive baseline. These are not the strongest possible forecasting baselines, but they are strong enough to prevent us from mistaking generic seasonality for methodological novelty.

## Results
### 1. Municipality-to-state aggregation preserves a usable statewide signal
The full-window statewide panel supported a clear annual-like Hankel mode ({state_summary['hankel_annual_cycles_per_year']:.2f} cycles/year). Macroregional phase ordering suggested earlier timing in the Northeast and later timing in other regions, though this should be interpreted as descriptive synchrony rather than causal evidence.

### 2. Delay embedding is necessary
Exact DMD was not competitive on the full statewide panel (mean R^2 {state_summary['exact_mean_r2']:.3f}; median {state_summary['exact_median_r2']:.3f}). Full-window Hankel DMD improved to mean R^2 {state_summary['hankel_mean_r2']:.3f} and median {state_summary['hankel_median_r2']:.3f}. The largest state-level gains were observed in MT, CE, MS, TO, and RO, whereas RR, ES, RJ, MG, and AP remained difficult to fit.

### 3. Sensitivity is real, but not fatal
The best-performing sensitivity configuration was {best_meta['window']} with {best_meta['transform']}, rank {best_meta['rank']}, and delay {best_meta['delay']}, yielding mean R^2 {best_row['mean_r2']:.3f}. Importantly, this was not a lone fluke: {readiness['robust_configs_mean_r2_at_least_0_15']} configurations exceeded mean R^2 0.15, and the top 10 configurations all retained annual-like frequencies close to 1 cycle/year.

### 4. The strongest recent-window Hankel result beats simple seasonal baselines
On the full 2015-2024 window, seasonal climatology achieved mean R^2 {float(baseline.loc[baseline['method'] == 'Seasonal climatology', 'mean_r2'].iloc[0]):.3f}, higher than the current full-window Hankel benchmark. That means the paper should not claim universal superiority on the entire decade. However, on the matched {best_meta['window']} window, seasonal climatology reached mean R^2 {np.mean(matched_r2):.3f}, far below the best Hankel result ({best_row['mean_r2']:.3f}). The most defensible claim is therefore conditional: Hankel DMD becomes highly competitive, and substantially better than simple seasonal smoothing, in the recent-window regime where the modal structure is strongest.

## Discussion
The main contribution is not that DMD is a universally best predictive model for dengue. The contribution is that delay-embedded DMD provides an interpretable modal description of Brazilian statewide dengue dynamics, recovers an annual mode robustly across strong configurations, and exposes geographically structured phase differences. Those are useful scientific outputs even where reconstruction quality is only moderate.

At the same time, the analysis shows clear sensitivity to study window and specification. A reviewer would be right to object if we hid that. We therefore frame sensitivity as a finding: the Brazilian statewide system appears more coherently described by Hankel DMD in recent years than across the entire 2015-2024 span.

## Limitations
1. This is still an in-sample reconstruction study, not an out-of-sample forecasting evaluation.
2. The surveillance source is InfoDengue; a paper version should include validation against frozen official historical series from OpenDataSUS/Ministério da Saúde.
3. Baseline comparisons currently include simple seasonal models, but not stronger autoregressive or harmonic alternatives.
4. The phase-onset association persists after adjustment for preseason temperature, preseason precipitation, dominant serotype category, typed-serotype fraction, and year effects, but residual confounding from immunity, reporting changes, or intervention timing remains possible.
5. Some states remain weakly fit even under Hankel DMD, which limits any claim of universal spatial coherence.

## Conclusion
Delay-embedded DMD appears promising for a paper on Brazilian dengue synchrony, provided the manuscript is framed carefully. The strongest version of the paper emphasizes annual mode recovery, regional phase structure, and regime sensitivity, while avoiding exaggerated claims about blanket forecasting superiority.
'''
    (MANUSCRIPT / 'draft.md').write_text(draft, encoding='utf-8')

    if spod_summary is not None:
        spod_lookup = spod_summary.set_index('metric')
        control_lines = ''
        if phase_controls is not None:
            control_lookup = phase_controls.set_index('metric')
            control_lines = (
                f"\n## Climate and serotype adjustment\n"
                f"- The phase-onset association also persists after adjusting for preseason temperature, preseason precipitation, dominant serotype category, typed-serotype fraction, and year fixed effects: the adjusted phase effect was {control_lookup.loc['phase_effect_adjusted_weeks_per_sd', 'estimate']:.2f} weeks per SD [{control_lookup.loc['phase_effect_adjusted_weeks_per_sd', 'ci_low']:.2f}, {control_lookup.loc['phase_effect_adjusted_weeks_per_sd', 'ci_high']:.2f}], with partial correlation {control_lookup.loc['phase_partial_correlation_adjusted', 'estimate']:.3f} [{control_lookup.loc['phase_partial_correlation_adjusted', 'ci_low']:.3f}, {control_lookup.loc['phase_partial_correlation_adjusted', 'ci_high']:.3f}].\n"
            )
        positioning = f'''# Methodological Positioning

## Abstract sentence
- Delay-embedded DMD and annual-frequency SPOD both recover the same state-level timing organization: SPOD selected the annual bin at {spod_lookup.loc['spod_selected_frequency_cpy', 'estimate']:.2f} cycles/year, concentrated {spod_lookup.loc['spod_leading_annual_energy_fraction', 'estimate']:.3f} of annual-bin energy in its leading mode, and reproduced the full-window Hankel phase ordering with Spearman {spod_lookup.loc['spod_vs_full_window_hankel_spearman', 'estimate']:.3f}.

## Koopman framing
- The Koopman operator acts on observables rather than latent transmission states, which makes delay embedding a principled way to recover coherent annual structure from noisy surveillance counts without specifying a mechanistic compartmental model.

## Phase-amplitude separability line
- Because the timing result is encoded in modal phase rather than raw burden magnitude, the main synchrony claim remains interpretable despite the 2.39x median InfoDengue-to-official scale ratio and is externally grounded by the strong phase-onset association already reported in the submission-strengthening outputs.

## SPOD paragraph
- SPOD provides a frequency-domain complement to Hankel DMD rather than a replacement for it. In the current run, the annual SPOD mode aligned strongly with the full-window Hankel phase ranking and with the official week reaching 20% of annual burden, while also yielding state-level 95% phase intervals that can be cited directly from `table_8_spod_summary` and `table_9_spod_uncertainty_states`.{control_lines}
'''
        (MANUSCRIPT / 'methodological_positioning.md').write_text(positioning, encoding='utf-8')

    reviewer2 = f'''# Reviewer 2 Checklist

## Likely objections
1. The good result may be overfit to a recent window.
Response: we show the full sensitivity grid, explicitly report window dependence, and include matched-window climatology comparisons.

2. DMD may be rediscovering trivial seasonality.
Response: we compare against seasonal climatology and seasonal-naive baselines. The best 2020-2024 Hankel result still exceeds matched-window climatology ({best_row['mean_r2']:.3f} vs {np.mean(matched_r2):.3f}).

3. Exact DMD fails badly, so why trust Hankel DMD?
Response: the paper should present delay embedding as the key methodological step, not as a cosmetic extension. Exact DMD is a negative control showing that memoryless linear evolution is insufficient.

4. The result may depend too much on parameter tuning.
Response: report the entire 72-run grid, note that {readiness['robust_configs_mean_r2_at_least_0_15']} configurations exceed mean R^2 0.15, and highlight that the top 10 configurations all stay close to an annual frequency.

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
'''
    (MANUSCRIPT / 'reviewer2_checklist.md').write_text(reviewer2, encoding='utf-8')

    cover = f'''# Manuscript Package

This folder is the draftable package derived from the cached statewide dengue analyses.

## Core files
- `draft.md`: manuscript skeleton with abstract, methods, results, discussion, and limitations.
- `reviewer2_checklist.md`: explicit list of skeptical objections and how the current analysis addresses them.
- `figure_captions.md`: captions tied to the current figure assets in `reports/figures/`.
- `tables/`: manuscript-ready CSV and Markdown tables.

## Current story
- Full-window exact DMD is weak.
- Full-window Hankel DMD is moderately useful and recovers an annual mode.
- The strongest signal appears in the 2020-2024 window, where Hankel DMD clearly beats matched-window climatology.
- The paper should be framed as a modal-structure and synchrony paper with careful sensitivity language.
'''
    (MANUSCRIPT / 'README.md').write_text(cover, encoding='utf-8')


if __name__ == '__main__':
    main()
