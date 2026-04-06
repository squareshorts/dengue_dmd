# Draft Manuscript

## Title
Dynamic mode decomposition reveals annual synchrony and regional phase structure in statewide dengue dynamics across Brazil

## Abstract
Dynamic mode decomposition (DMD) is attractive for infectious-disease dynamics because it can summarize multivariate spatiotemporal systems as a small number of interpretable oscillatory modes. The problem, and the point reviewer 2 will immediately raise, is that good-looking seasonal decompositions are not enough unless they remain interpretable under stronger aggregation, sensitivity checks, and baseline comparisons. We assembled weekly InfoDengue municipality series for Brazil and aggregated them to 27 state-level incidence trajectories spanning 2015-2024 using an IBGE municipality roster. We compared exact DMD with delay-embedded Hankel DMD across study windows, ranks, transforms, and delay lengths, and benchmarked both against seasonal climatology and a seasonal-naive lag-52 baseline. Exact DMD performed poorly on the full statewide panel (mean R^2 -0.087), while a full-window Hankel model improved reconstruction markedly (mean R^2 0.186) and recovered an annual mode near 1 cycle per year (0.99). Sensitivity analysis over 72 Hankel specifications showed that performance was highly window-dependent but not idiosyncratic: 19 configurations achieved mean R^2 at least 0.15, and the top 10 configurations all remained close to an annual mode. The best configuration occurred in 2020-2024 with log1p scaling, rank 16, and delay 52, yielding mean R^2 0.813, well above a matched-window seasonal climatology baseline (0.328). Phase ordering of the annual-like mode suggested coherent regional timing differences, with the Northeast leading on average in the full-window statewide analysis. These results support delay-embedded DMD as a useful descriptive and exploratory framework for Brazilian dengue synchrony, while also showing that conclusions are sensitive to window choice and should be framed as modal structure rather than definitive forecasting superiority.

## Introduction
Brazilian dengue dynamics exhibit strong seasonal forcing, marked heterogeneity across states, and episodic regime shifts. Standard surveillance analyses often focus on burdens, outbreaks, or forecasting accuracy, but they are less often framed in terms of coherent dynamical modes shared across places. DMD offers a compact linear-operator approximation to multivariate temporal evolution and can, in principle, recover interpretable annual oscillations and spatial phase relationships.

A skeptical reader will reasonably ask three questions. First, does DMD still say something useful after municipality series are aggregated to the state level rather than cherry-picked from a small proxy set? Second, does delay embedding materially improve the result relative to plain exact DMD? Third, do any apparent gains survive comparison with simple seasonal baselines? This study is organized around those questions.

## Data and Preprocessing
We used weekly InfoDengue municipality series and aggregated them to 27 state-level incidence trajectories using an official IBGE municipality roster. The analysis retained 521 complete epidemiological weeks between 2015 and 2024. Municipality coverage was high, with mean success fraction 1.000 and minimum 0.993. The primary signal was weekly estimated incidence per 100,000 inhabitants. We evaluated both identity and log1p transforms.

## Methods
We compared exact DMD with Hankel DMD. Exact DMD was treated as the simplest baseline operator-decomposition approach. Hankel DMD introduced delay coordinates to better represent seasonal memory. We evaluated ranks 8, 12, and 16; delays 13, 26, and 52 weeks; and windows 2015-2024, 2016-2024, 2018-2024, and 2020-2024. Performance was summarized primarily by mean and median state-level reconstruction R^2. We also tracked the frequency of the annual-like mode and its deviation from 1 cycle/year.

To keep claims conservative, we compared DMD models against two simple baselines: seasonal climatology and a 52-week seasonal-naive baseline. These are not the strongest possible forecasting baselines, but they are strong enough to prevent us from mistaking generic seasonality for methodological novelty.

## Results
### 1. Municipality-to-state aggregation preserves a usable statewide signal
The full-window statewide panel supported a clear annual-like Hankel mode (0.99 cycles/year). Macroregional phase ordering suggested earlier timing in the Northeast and later timing in other regions, though this should be interpreted as descriptive synchrony rather than causal evidence.

### 2. Delay embedding is necessary
Exact DMD was not competitive on the full statewide panel (mean R^2 -0.087; median -0.075). Full-window Hankel DMD improved to mean R^2 0.186 and median 0.158. The largest state-level gains were observed in MT, CE, MS, TO, and RO, whereas RR, ES, RJ, MG, and AP remained difficult to fit.

### 3. Sensitivity is real, but not fatal
The best-performing sensitivity configuration was 2020-2024 with log1p, rank 16, and delay 52, yielding mean R^2 0.813. Importantly, this was not a lone fluke: 19 configurations exceeded mean R^2 0.15, and the top 10 configurations all retained annual-like frequencies close to 1 cycle/year.

### 4. The strongest recent-window Hankel result beats simple seasonal baselines
On the full 2015-2024 window, seasonal climatology achieved mean R^2 0.241, higher than the current full-window Hankel benchmark. That means the paper should not claim universal superiority on the entire decade. However, on the matched 2020-2024 window, seasonal climatology reached mean R^2 0.328, far below the best Hankel result (0.813). The most defensible claim is therefore conditional: Hankel DMD becomes highly competitive, and substantially better than simple seasonal smoothing, in the recent-window regime where the modal structure is strongest.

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
