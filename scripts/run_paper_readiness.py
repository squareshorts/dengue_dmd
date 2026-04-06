from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14, 'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 13, 'figure.titlesize': 18})

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dengue_dmd.dmd import cycles_per_year, fit_exact_dmd, fit_hankel_dmd, mode_energy, standardize_rows


FIGURE_DIR = ROOT / 'reports' / 'figures'
PROCESSED_DIR = ROOT / 'data' / 'processed'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run paper-readiness sensitivity and baseline analyses on the cached statewide panel.')
    parser.add_argument('--data-path', default=str(PROCESSED_DIR / 'infodengue_states_2015_2024.csv'))
    parser.add_argument('--windows', nargs='*', default=['2015-2024', '2016-2024', '2018-2024', '2020-2024'])
    parser.add_argument('--transforms', nargs='*', default=['identity', 'log1p'])
    parser.add_argument('--ranks', nargs='*', type=int, default=[8, 12, 16])
    parser.add_argument('--delays', nargs='*', type=int, default=[13, 26, 52])
    parser.add_argument('--exact-rank', type=int, default=12)
    parser.add_argument('--current-delays', type=int, default=26)
    return parser.parse_args()


def ensure_dirs() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def parse_window(window: str) -> tuple[int, int]:
    start_str, end_str = window.split('-', maxsplit=1)
    return int(start_str), int(end_str)


def apply_transform(matrix: np.ndarray, transform: str) -> np.ndarray:
    if transform == 'identity':
        return matrix.copy()
    if transform == 'log1p':
        return np.log1p(matrix)
    raise ValueError(f'Unsupported transform: {transform}')


def invert_transform(matrix: np.ndarray, transform: str) -> np.ndarray:
    if transform == 'identity':
        return np.maximum(matrix, 0.0)
    if transform == 'log1p':
        return np.maximum(np.expm1(matrix), 0.0)
    raise ValueError(f'Unsupported transform: {transform}')


def choose_annual_mode(frequencies: np.ndarray, energies: np.ndarray, omega: np.ndarray) -> int:
    positive = np.where(np.imag(omega) > 0)[0]
    if len(positive) == 0:
        return int(np.argmin(np.abs(frequencies - 1.0)))

    candidates = positive[np.argsort(np.abs(frequencies[positive] - 1.0))]
    narrow_band = [idx for idx in candidates if 0.5 <= frequencies[idx] <= 1.5]
    pool = np.array(narrow_band if narrow_band else candidates[: min(4, len(candidates))], dtype=int)
    return int(pool[np.argmax(energies[pool])])


def r2_by_row(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    scores = np.zeros(observed.shape[0], dtype=float)
    for idx in range(observed.shape[0]):
        mask = np.isfinite(predicted[idx])
        y = observed[idx, mask]
        yhat = predicted[idx, mask]
        ss_tot = np.sum((y - y.mean()) ** 2)
        if ss_tot == 0.0:
            scores[idx] = 0.0
            continue
        scores[idx] = 1.0 - (np.sum((y - yhat) ** 2) / ss_tot)
    return scores


def build_panel(long_data: pd.DataFrame, state_order: pd.DataFrame, start_year: int, end_year: int) -> pd.DataFrame:
    subset = long_data[(long_data['data_iniSE'].dt.year >= start_year) & (long_data['data_iniSE'].dt.year <= end_year)].copy()
    panel = (
        subset.pivot(index='uf', columns='SE', values='p_inc100k')
        .reindex(state_order['uf'])
        .sort_index(axis=1)
        .dropna(axis=1)
    )
    return panel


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


def seasonal_naive_52(panel: pd.DataFrame) -> np.ndarray:
    observed = panel.to_numpy(dtype=float)
    prediction = np.full_like(observed, np.nan)
    if observed.shape[1] > 52:
        prediction[:, 52:] = observed[:, :-52]
    return prediction


def evaluate_hankel(panel: pd.DataFrame, transform: str, rank: int, delays: int) -> dict:
    observed = panel.to_numpy(dtype=float)
    transformed = apply_transform(observed, transform=transform)
    standardized, means, stds = standardize_rows(transformed)
    hankel = fit_hankel_dmd(standardized, rank=rank, delays=delays)
    reconstructed = invert_transform((hankel.reconstruction * stds) + means, transform=transform)
    r2 = r2_by_row(observed, reconstructed)
    freqs = cycles_per_year(hankel.embedded)
    energies = mode_energy(hankel.embedded)
    annual_idx = choose_annual_mode(freqs, energies, hankel.embedded.omega)
    return {
        'reconstruction': reconstructed,
        'r2': r2,
        'mean_r2': float(np.mean(r2)),
        'median_r2': float(np.median(r2)),
        'annual_cycles_per_year': float(freqs[annual_idx]),
        'annual_energy': float(energies[annual_idx]),
    }


def evaluate_exact(panel: pd.DataFrame, transform: str, rank: int) -> dict:
    observed = panel.to_numpy(dtype=float)
    transformed = apply_transform(observed, transform=transform)
    standardized, means, stds = standardize_rows(transformed)
    exact = fit_exact_dmd(standardized, rank=rank)
    reconstructed = invert_transform((exact.reconstruction * stds) + means, transform=transform)
    r2 = r2_by_row(observed, reconstructed)
    freqs = cycles_per_year(exact)
    energies = mode_energy(exact)
    annual_idx = choose_annual_mode(freqs, energies, exact.omega)
    return {
        'reconstruction': reconstructed,
        'r2': r2,
        'mean_r2': float(np.mean(r2)),
        'median_r2': float(np.median(r2)),
        'annual_cycles_per_year': float(freqs[annual_idx]),
        'annual_energy': float(energies[annual_idx]),
    }


def plot_sensitivity_heatmaps(results: pd.DataFrame, windows: list[str], transforms: list[str], ranks: list[int], delays: list[int], output_path: Path) -> None:
    fig, axes = plt.subplots(len(transforms), len(windows), figsize=(4 * len(windows), 4 * len(transforms)), sharex=True, sharey=True)
    if len(transforms) == 1 and len(windows) == 1:
        axes = np.array([[axes]])
    elif len(transforms) == 1:
        axes = np.array([axes])
    elif len(windows) == 1:
        axes = np.array([[ax] for ax in axes])

    for row_idx, transform in enumerate(transforms):
        for col_idx, window in enumerate(windows):
            ax = axes[row_idx, col_idx]
            subset = results[(results['transform'] == transform) & (results['window'] == window)].copy()
            heatmap = np.full((len(delays), len(ranks)), np.nan)
            for i, delay in enumerate(delays):
                for j, rank in enumerate(ranks):
                    match = subset[(subset['delay'] == delay) & (subset['rank'] == rank)]
                    if not match.empty:
                        heatmap[i, j] = match.iloc[0]['mean_r2']
            im = ax.imshow(heatmap, cmap='viridis', aspect='auto')
            for i, delay in enumerate(delays):
                for j, rank in enumerate(ranks):
                    value = heatmap[i, j]
                    if np.isfinite(value):
                        ax.text(j, i, f'{value:.2f}', ha='center', va='center', color='white', fontsize=8)
            ax.set_title(f'{transform}, {window}')
            ax.set_xticks(range(len(ranks)))
            ax.set_xticklabels(ranks)
            ax.set_yticks(range(len(delays)))
            ax.set_yticklabels(delays)
            if row_idx == len(transforms) - 1:
                ax.set_xlabel('Rank')
            if col_idx == 0:
                ax.set_ylabel('Delay')

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88)
    cbar.set_label('Mean R^2')
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_baseline_comparison(baselines: pd.DataFrame, output_path: Path) -> None:
    order = baselines.sort_values('mean_r2')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    axes[0].barh(order['method'], order['mean_r2'], color='#4c78a8')
    axes[0].set_title(r'Mean $R^2$')
    axes[0].axvline(0.0, color='0.2', linewidth=1)
    axes[1].barh(order['method'], order['median_r2'], color='#f58518')
    axes[1].set_title(r'Median $R^2$')
    axes[1].axvline(0.0, color='0.2', linewidth=1)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ensure_dirs()

    long_data = pd.read_csv(args.data_path, parse_dates=['data_iniSE'])
    state_order = long_data[['uf', 'state', 'macroregion']].drop_duplicates('uf').sort_values('uf').reset_index(drop=True)

    sensitivity_records = []
    for window in args.windows:
        start_year, end_year = parse_window(window)
        panel = build_panel(long_data, state_order, start_year=start_year, end_year=end_year)
        for transform in args.transforms:
            for rank in args.ranks:
                for delay in args.delays:
                    print(f'Running grid: window={window}, transform={transform}, rank={rank}, delay={delay}')
                    result = evaluate_hankel(panel, transform=transform, rank=rank, delays=delay)
                    sensitivity_records.append(
                        {
                            'window': window,
                            'start_year': start_year,
                            'end_year': end_year,
                            'transform': transform,
                            'rank': rank,
                            'delay': delay,
                            'mean_r2': result['mean_r2'],
                            'median_r2': result['median_r2'],
                            'annual_cycles_per_year': result['annual_cycles_per_year'],
                            'annual_energy': result['annual_energy'],
                            'annual_freq_error': abs(result['annual_cycles_per_year'] - 1.0),
                        }
                    )

    sensitivity = pd.DataFrame.from_records(sensitivity_records)
    sensitivity.to_csv(ROOT / 'reports' / 'sensitivity_grid_results.csv', index=False)
    plot_sensitivity_heatmaps(
        sensitivity,
        windows=args.windows,
        transforms=args.transforms,
        ranks=args.ranks,
        delays=args.delays,
        output_path=FIGURE_DIR / 'sensitivity_heatmap.png',
    )

    full_panel = build_panel(long_data, state_order, start_year=2015, end_year=2024)
    exact_current = evaluate_exact(full_panel, transform='log1p', rank=args.exact_rank)
    hankel_current = evaluate_hankel(full_panel, transform='log1p', rank=args.exact_rank, delays=args.current_delays)
    climatology_prediction = seasonal_climatology(full_panel)
    climatology_r2 = r2_by_row(full_panel.to_numpy(dtype=float), climatology_prediction)
    naive_prediction = seasonal_naive_52(full_panel)
    naive_r2 = r2_by_row(full_panel.to_numpy(dtype=float), naive_prediction)

    best_config = sensitivity.sort_values(['mean_r2', 'median_r2'], ascending=False).iloc[0]
    best_window_panel = build_panel(
        long_data,
        state_order,
        start_year=int(best_config['start_year']),
        end_year=int(best_config['end_year']),
    )
    hankel_best = evaluate_hankel(
        best_window_panel,
        transform=str(best_config['transform']),
        rank=int(best_config['rank']),
        delays=int(best_config['delay']),
    )

    baseline_rows = [
        {
            'method': 'Exact DMD (2015-2024, log1p, rank 12)',
            'window': '2015-2024',
            'mean_r2': exact_current['mean_r2'],
            'median_r2': exact_current['median_r2'],
        },
        {
            'method': 'Hankel DMD current (2015-2024, log1p, rank 12, delay 26)',
            'window': '2015-2024',
            'mean_r2': hankel_current['mean_r2'],
            'median_r2': hankel_current['median_r2'],
        },
        {
            'method': f"Hankel DMD best grid ({best_config['window']}, {best_config['transform']}, rank {int(best_config['rank'])}, delay {int(best_config['delay'])})",
            'window': str(best_config['window']),
            'mean_r2': hankel_best['mean_r2'],
            'median_r2': hankel_best['median_r2'],
        },
        {
            'method': 'Seasonal climatology',
            'window': '2015-2024',
            'mean_r2': float(np.mean(climatology_r2)),
            'median_r2': float(np.median(climatology_r2)),
        },
        {
            'method': 'Seasonal naive (lag 52)',
            'window': '2015-2024',
            'mean_r2': float(np.mean(naive_r2)),
            'median_r2': float(np.median(naive_r2)),
        },
    ]
    baselines = pd.DataFrame.from_records(baseline_rows)
    baselines.to_csv(ROOT / 'reports' / 'baseline_comparison.csv', index=False)
    plot_baseline_comparison(baselines, FIGURE_DIR / 'baseline_comparison.png')

    top_configs = sensitivity.sort_values('mean_r2', ascending=False).head(10)
    annual_stable_top = int(np.sum(top_configs['annual_freq_error'] <= 0.1))
    robust_configs = int(np.sum(sensitivity['mean_r2'] >= 0.15))

    summary = {
        'best_grid_window': str(best_config['window']),
        'best_grid_transform': str(best_config['transform']),
        'best_grid_rank': int(best_config['rank']),
        'best_grid_delay': int(best_config['delay']),
        'best_grid_mean_r2': float(best_config['mean_r2']),
        'best_grid_median_r2': float(best_config['median_r2']),
        'best_grid_annual_cycles_per_year': float(best_config['annual_cycles_per_year']),
        'robust_configs_mean_r2_at_least_0_15': robust_configs,
        'top10_configs_within_0_1_of_annual_cycle': annual_stable_top,
        'exact_current_mean_r2': exact_current['mean_r2'],
        'hankel_current_mean_r2': hankel_current['mean_r2'],
        'climatology_mean_r2': float(np.mean(climatology_r2)),
        'seasonal_naive_mean_r2': float(np.mean(naive_r2)),
    }
    (ROOT / 'reports' / 'paper_readiness_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    if hankel_best['mean_r2'] > np.mean(climatology_r2):
        narrative = 'The best Hankel configuration outperformed the simple seasonal climatology baseline on mean R^2, which strengthens the case for DMD as more than a descriptive seasonal smoother.'
    else:
        narrative = 'The best Hankel configuration did not beat the simple seasonal climatology baseline on mean R^2, so the strongest paper angle is modal structure and synchrony rather than pure reconstruction skill.'

    summary_lines = [
        '# Paper Readiness Summary',
        '',
        '## Sensitivity grid',
        f"- Grid size: {len(sensitivity)} Hankel runs",
        f"- Best configuration: window {best_config['window']}, transform {best_config['transform']}, rank {int(best_config['rank'])}, delay {int(best_config['delay'])}",
        f"- Best mean R^2: {best_config['mean_r2']:.3f}",
        f"- Best median R^2: {best_config['median_r2']:.3f}",
        f"- Best annual-mode frequency: {best_config['annual_cycles_per_year']:.2f} cycles/year",
        f"- Configurations with mean R^2 >= 0.15: {robust_configs}",
        f"- Top-10 configs within 0.1 cycles/year of annual: {annual_stable_top}",
        '',
        '## Baselines',
    ]
    for row in baselines.sort_values('mean_r2', ascending=False).itertuples(index=False):
        summary_lines.append(f'- {row.method}: mean R^2 = {row.mean_r2:.3f}, median R^2 = {row.median_r2:.3f}')

    summary_lines.extend(
        [
            '',
            '## Read',
            f'- {narrative}',
            '- Exact DMD remains too weak to carry the paper by itself.',
            '- Hankel DMD appears robust enough to justify a methods/results section, especially when paired with phase-mode interpretation and geographic synchronization.',
            '- A publication draft should still include comparisons to additional seasonal baselines or forecasting models before making strong performance claims.',
        ]
    )
    (ROOT / 'reports' / 'paper_readiness_summary.md').write_text('\n'.join(summary_lines) + '\n', encoding='utf-8')

    outline_lines = [
        '# Paper Outline',
        '',
        '## Working title',
        '- Dynamic mode decomposition reveals annual synchrony and regional phase structure in statewide dengue dynamics across Brazil',
        '',
        '## Research question',
        '- Can delay-embedded DMD recover interpretable seasonal modes and regional phase differences in weekly Brazilian dengue incidence once municipality data are aggregated to the state level?',
        '',
        '## Data',
        '- Weekly InfoDengue municipality series aggregated to 27 state-level incidence series for 2015-2024.',
        '- Municipality roster from the official IBGE localities API.',
        '',
        '## Core methods',
        '- Build weekly state-by-time incidence matrix.',
        '- Compare exact DMD against Hankel DMD across ranks, delay lengths, transforms, and study windows.',
        '- Compare reconstruction quality against seasonal climatology and seasonal-naive baselines.',
        '- Interpret the annual mode via frequency, state phase ordering, and macroregional structure.',
        '',
        '## Current empirical take',
        f"- Best Hankel setting in the current grid: {best_config['window']}, {best_config['transform']}, rank {int(best_config['rank'])}, delay {int(best_config['delay'])}, mean R^2 {best_config['mean_r2']:.3f}.",
        f"- Current full-window Hankel benchmark: mean R^2 {hankel_current['mean_r2']:.3f}, median R^2 {hankel_current['median_r2']:.3f}.",
        f"- Current full-window exact DMD benchmark: mean R^2 {exact_current['mean_r2']:.3f}, median R^2 {exact_current['median_r2']:.3f}.",
        f"- Seasonal climatology benchmark: mean R^2 {np.mean(climatology_r2):.3f}, median R^2 {np.median(climatology_r2):.3f}.",
        '',
        '## Most defensible contribution',
        '- Emphasize interpretable modal structure, annual frequency recovery, and cross-state phase organization.',
        '- Treat reconstruction scores as supporting evidence rather than the sole headline unless DMD also survives stronger baseline comparisons.',
        '',
        '## Next analyses before drafting',
        '- Add out-of-sample validation or rolling-origin evaluation.',
        '- Add one or two stronger seasonal baselines such as harmonic regression or a simple statewise autoregressive seasonal model.',
        '- Quantify uncertainty in phase ordering across windows and model settings.',
        '- Test whether macroregional phase differences align with climate covariates or outbreak timing literature.',
    ]
    (ROOT / 'reports' / 'paper_outline.md').write_text('\n'.join(outline_lines) + '\n', encoding='utf-8')

    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()


