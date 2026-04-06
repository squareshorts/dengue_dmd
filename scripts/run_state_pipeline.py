from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
from dengue_dmd.geo import load_or_fetch_municipalities, load_state_metadata
from dengue_dmd.infodengue import aggregate_state_from_municipalities, panel_from_long_form


RAW_GEO_DIR = ROOT / 'data' / 'geo'
INTERIM_DIR = ROOT / 'data' / 'interim' / 'state_aggregates'
PROCESSED_DIR = ROOT / 'data' / 'processed'
FIGURE_DIR = ROOT / 'reports' / 'figures'

MACROREGION_COLORS = {
    'North': '#1b9e77',
    'Northeast': '#d95f02',
    'Center-West': '#7570b3',
    'Southeast': '#e7298a',
    'South': '#66a61e',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run the statewide municipality-aggregated dengue DMD pipeline.')
    parser.add_argument('--start-year', type=int, default=2015)
    parser.add_argument('--end-year', type=int, default=2024)
    parser.add_argument('--rank', type=int, default=12)
    parser.add_argument('--delays', type=int, default=26)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--transform', choices=['identity', 'log1p'], default='log1p')
    parser.add_argument('--ufs', nargs='*', help='Optional subset of states to fetch, for debugging or partial runs.')
    parser.add_argument('--refresh-roster', action='store_true')
    parser.add_argument('--refresh-aggregate', action='store_true')
    parser.add_argument('--progress-every', type=int, default=100)
    return parser.parse_args()


def ensure_dirs() -> None:
    RAW_GEO_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def choose_annual_mode(frequencies: np.ndarray, energies: np.ndarray, omega: np.ndarray) -> int:
    positive = np.where(np.imag(omega) > 0)[0]
    if len(positive) == 0:
        return int(np.argmin(np.abs(frequencies - 1.0)))

    candidates = positive[np.argsort(np.abs(frequencies[positive] - 1.0))]
    narrow_band = [idx for idx in candidates if 0.5 <= frequencies[idx] <= 1.5]
    pool = np.array(narrow_band if narrow_band else candidates[: min(4, len(candidates))], dtype=int)
    return int(pool[np.argmax(energies[pool])])


def wrapped_weeks(phases: np.ndarray) -> np.ndarray:
    reference = phases[0]
    centered = np.angle(np.exp(1j * (phases - reference)))
    return centered * 52.0 / (2.0 * np.pi)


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


def r2_by_row(observed: np.ndarray, reconstructed: np.ndarray) -> np.ndarray:
    ss_res = np.sum((observed - reconstructed) ** 2, axis=1)
    ss_tot = np.sum((observed - observed.mean(axis=1, keepdims=True)) ** 2, axis=1)
    ss_tot[ss_tot == 0.0] = 1.0
    return 1.0 - (ss_res / ss_tot)


def plot_eigenvalue_comparison(exact_eigvals: np.ndarray, hankel_eigvals: np.ndarray, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    theta = np.linspace(0, 2 * np.pi, 512)
    for ax, eigvals, title, color in [
        (axes[0], exact_eigvals, 'Exact DMD Spectrum', '#4c78a8'),
        (axes[1], hankel_eigvals, 'Hankel DMD Spectrum', '#f58518'),
    ]:
        ax.plot(np.cos(theta), np.sin(theta), linestyle='--', color='0.75', linewidth=1)
        ax.scatter(eigvals.real, eigvals.imag, s=55, color=color)
        ax.axhline(0.0, color='0.85', linewidth=1)
        ax.axvline(0.0, color='0.85', linewidth=1)
        ax.set_title(title)
        ax.set_xlabel('Real')
        ax.set_aspect('equal', adjustable='box')
    axes[0].set_ylabel('Imaginary')
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_phase_bars(phase_frame: pd.DataFrame, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    colors = [MACROREGION_COLORS[region] for region in phase_frame['macroregion']]
    ax.bar(phase_frame['uf'], phase_frame['phase_weeks'], color=colors)
    ax.axhline(0.0, color='0.2', linewidth=1)
    ax.set_ylabel('Wrapped phase (weeks)')
    ax.set_title(title)
    ax.tick_params(axis='x', rotation=45)
    legend_handles = [
        plt.Line2D([0], [0], color=color, lw=6, label=region)
        for region, color in MACROREGION_COLORS.items()
    ]
    ax.legend(handles=legend_handles, title='Macroregion', frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_reconstruction(
    panel: pd.DataFrame,
    exact_reconstruction: np.ndarray,
    hankel_reconstruction: np.ndarray,
    output_path: Path,
    selected_ufs: list[str],
) -> None:
    weeks = panel.columns.astype(str)
    fig, axes = plt.subplots(len(selected_ufs), 1, figsize=(12, 9), sharex=True)
    if len(selected_ufs) == 1:
        axes = [axes]

    for ax, uf in zip(axes, selected_ufs):
        idx = panel.index.get_loc(uf)
        ax.plot(weeks, panel.loc[uf].to_numpy(), color='#4c78a8', linewidth=1.1, label='Observed')
        ax.plot(weeks, exact_reconstruction[idx], color='#9ecae9', linewidth=1.0, label='Exact DMD')
        ax.plot(weeks, hankel_reconstruction[idx], color='#f58518', linewidth=1.0, label='Hankel DMD')
        ax.set_title(uf)
        ax.grid(alpha=0.2)

    axes[0].legend(frameon=False, ncol=3)
    tick_step = max(1, len(weeks) // 10)
    tick_positions = np.arange(0, len(weeks), tick_step)
    axes[-1].set_xticks(tick_positions)
    axes[-1].set_xticklabels(weeks[tick_positions], rotation=45, ha='right')
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_fit_improvement(metrics: pd.DataFrame, output_path: Path) -> None:
    ordered = metrics.sort_values('r2_gain').reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    colors = [MACROREGION_COLORS[region] for region in ordered['macroregion']]
    ax.bar(ordered['uf'], ordered['r2_gain'], color=colors)
    ax.axhline(0.0, color='0.2', linewidth=1)
    ax.set_ylabel('Hankel R^2 minus Exact R^2')
    ax.tick_params(axis='x', rotation=45)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def select_example_ufs(metrics: pd.DataFrame) -> list[str]:
    preferred = [uf for uf in ['AM', 'CE', 'RJ', 'SP'] if uf in set(metrics['uf'])]
    if len(preferred) >= 4:
        return preferred[:4]
    top = metrics.sort_values('mean_incidence', ascending=False)['uf'].tolist()
    seen = set(preferred)
    for uf in top:
        if uf not in seen:
            preferred.append(uf)
            seen.add(uf)
        if len(preferred) == min(4, len(metrics)):
            break
    return preferred


def main() -> None:
    args = parse_args()
    ensure_dirs()

    state_metadata = load_state_metadata(ROOT / 'data' / 'geo' / 'state_capitals.csv')
    municipalities = load_or_fetch_municipalities(
        RAW_GEO_DIR / 'ibge_municipalities.csv',
        refresh=args.refresh_roster,
    )

    if args.ufs:
        selected = [uf.upper() for uf in args.ufs]
        state_metadata = state_metadata[state_metadata['uf'].isin(selected)].copy()
        municipalities = municipalities[municipalities['uf'].isin(selected)].copy()

    state_long, coverage = aggregate_state_from_municipalities(
        municipalities=municipalities,
        state_metadata=state_metadata,
        start_year=args.start_year,
        end_year=args.end_year,
        workers=args.workers,
        cache_dir=INTERIM_DIR,
        refresh=args.refresh_aggregate,
        progress_every=args.progress_every,
    )

    window_tag = f'{args.start_year}_{args.end_year}'
    state_long.to_csv(PROCESSED_DIR / f'infodengue_states_{window_tag}.csv', index=False)
    coverage.to_csv(PROCESSED_DIR / f'state_coverage_{window_tag}.csv', index=False)

    panel = panel_from_long_form(state_long, state_metadata, value_col='p_inc100k')
    total_weeks_before_drop = panel.shape[1]
    panel = panel.dropna(axis=1)
    if panel.empty:
        raise RuntimeError('No complete weeks remained after dropping missing values.')

    observed = panel.to_numpy(dtype=float)
    transformed = apply_transform(observed, transform=args.transform)
    standardized, means, stds = standardize_rows(transformed)

    exact = fit_exact_dmd(standardized, rank=args.rank)
    hankel = fit_hankel_dmd(standardized, rank=args.rank, delays=args.delays)

    exact_transformed = (exact.reconstruction * stds) + means
    hankel_transformed = (hankel.reconstruction * stds) + means
    exact_reconstructed = invert_transform(exact_transformed, transform=args.transform)
    hankel_reconstructed = invert_transform(hankel_transformed, transform=args.transform)

    exact_r2 = r2_by_row(observed, exact_reconstructed)
    hankel_r2 = r2_by_row(observed, hankel_reconstructed)

    exact_freqs = cycles_per_year(exact)
    exact_energies = mode_energy(exact)
    exact_annual_idx = choose_annual_mode(exact_freqs, exact_energies, exact.omega)

    hankel_freqs = cycles_per_year(hankel.embedded)
    hankel_energies = mode_energy(hankel.embedded)
    hankel_annual_idx = choose_annual_mode(hankel_freqs, hankel_energies, hankel.embedded.omega)

    phase_values = np.angle(hankel.observation_modes[:, hankel_annual_idx])
    phase_frame = state_metadata.set_index('uf').loc[panel.index].reset_index()
    phase_frame['phase_weeks'] = wrapped_weeks(phase_values)
    phase_frame['annual_mode_magnitude'] = np.abs(hankel.observation_modes[:, hankel_annual_idx])
    phase_frame = phase_frame.sort_values('phase_weeks').reset_index(drop=True)

    macroregion_phase = (
        phase_frame.groupby('macroregion', as_index=False)['phase_weeks']
        .mean()
        .sort_values('phase_weeks')
        .reset_index(drop=True)
    )

    metrics = state_metadata.set_index('uf').loc[panel.index].reset_index()
    metrics['mean_incidence'] = observed.mean(axis=1)
    metrics['r2_exact'] = exact_r2
    metrics['r2_hankel'] = hankel_r2
    metrics['r2_gain'] = metrics['r2_hankel'] - metrics['r2_exact']
    metrics.to_csv(ROOT / 'reports' / 'state_method_metrics.csv', index=False)
    phase_frame.to_csv(ROOT / 'reports' / 'state_hankel_phase.csv', index=False)
    macroregion_phase.to_csv(ROOT / 'reports' / 'state_macroregion_phase.csv', index=False)

    plot_eigenvalue_comparison(exact.eigvals, hankel.embedded.eigvals, FIGURE_DIR / 'state_exact_vs_hankel_spectrum.png')
    plot_phase_bars(phase_frame, FIGURE_DIR / 'state_hankel_phase.png', '')
    plot_fit_improvement(metrics, FIGURE_DIR / 'state_fit_gain.png')
    plot_reconstruction(
        panel=panel,
        exact_reconstruction=exact_reconstructed,
        hankel_reconstruction=hankel_reconstructed,
        output_path=FIGURE_DIR / 'state_reconstruction_examples.png',
        selected_ufs=select_example_ufs(metrics),
    )

    summary = {
        'study_window': f'{args.start_year}-{args.end_year}',
        'locations': int(panel.shape[0]),
        'complete_weeks': int(panel.shape[1]),
        'weeks_dropped_for_missingness': int(total_weeks_before_drop - panel.shape[1]),
        'rank_used': int(exact.rank),
        'delays': int(args.delays),
        'transform': args.transform,
        'coverage_mean_success_fraction': float(coverage['success_fraction'].mean()),
        'coverage_min_success_fraction': float(coverage['success_fraction'].min()),
        'exact_mean_r2': float(np.mean(exact_r2)),
        'exact_median_r2': float(np.median(exact_r2)),
        'hankel_mean_r2': float(np.mean(hankel_r2)),
        'hankel_median_r2': float(np.median(hankel_r2)),
        'mean_r2_gain': float(np.mean(hankel_r2 - exact_r2)),
        'median_r2_gain': float(np.median(hankel_r2 - exact_r2)),
        'exact_annual_cycles_per_year': float(exact_freqs[exact_annual_idx]),
        'hankel_annual_cycles_per_year': float(hankel_freqs[hankel_annual_idx]),
        'best_hankel_fit_uf': str(metrics.sort_values('r2_hankel', ascending=False).iloc[0]['uf']),
        'worst_hankel_fit_uf': str(metrics.sort_values('r2_hankel', ascending=True).iloc[0]['uf']),
    }
    (ROOT / 'reports' / 'state_pipeline_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    top_gain = metrics.sort_values('r2_gain', ascending=False).head(5)[['uf', 'r2_gain']]
    top_fit = metrics.sort_values('r2_hankel', ascending=False).head(5)[['uf', 'r2_hankel']]
    bottom_fit = metrics.sort_values('r2_hankel', ascending=True).head(5)[['uf', 'r2_hankel']]

    lines = [
        '# Statewide Dengue Hankel-DMD Summary',
        '',
        '## Setup',
        '- Source: InfoDengue municipality series aggregated to the state level',
        f'- Study window: {args.start_year}-{args.end_year}',
        f'- States retained: {panel.shape[0]}',
        f'- Complete weeks retained: {panel.shape[1]}',
        f'- Weeks dropped for missingness: {total_weeks_before_drop - panel.shape[1]}',
        f'- Transform: {args.transform}',
        f'- Exact/Hankel rank: {exact.rank}',
        f'- Hankel delays: {args.delays}',
        '',
        '## Coverage',
        f"- Mean municipality success fraction across retained states: {coverage['success_fraction'].mean():.3f}",
        f"- Minimum municipality success fraction across retained states: {coverage['success_fraction'].min():.3f}",
        '',
        '## Method comparison',
        f'- Exact DMD mean R^2: {np.mean(exact_r2):.3f}',
        f'- Exact DMD median R^2: {np.median(exact_r2):.3f}',
        f'- Hankel DMD mean R^2: {np.mean(hankel_r2):.3f}',
        f'- Hankel DMD median R^2: {np.median(hankel_r2):.3f}',
        f'- Mean R^2 gain from Hankel embedding: {np.mean(hankel_r2 - exact_r2):.3f}',
        f'- Median R^2 gain from Hankel embedding: {np.median(hankel_r2 - exact_r2):.3f}',
        '',
        '## Annual-mode read',
        f'- Exact DMD annual-like mode: {exact_freqs[exact_annual_idx]:.2f} cycles/year',
        f'- Hankel DMD annual-like mode: {hankel_freqs[hankel_annual_idx]:.2f} cycles/year',
        '',
        '## Macroregion mean phase ordering',
    ]
    for row in macroregion_phase.itertuples(index=False):
        lines.append(f'- {row.macroregion}: {row.phase_weeks:.2f} weeks')

    lines.extend(['', '## Largest Hankel gains'])
    for row in top_gain.itertuples(index=False):
        lines.append(f'- {row.uf}: gain = {row.r2_gain:.3f}')

    lines.extend(['', '## Best Hankel fits'])
    for row in top_fit.itertuples(index=False):
        lines.append(f'- {row.uf}: R^2 = {row.r2_hankel:.3f}')

    lines.extend(['', '## Weakest Hankel fits'])
    for row in bottom_fit.itertuples(index=False):
        lines.append(f'- {row.uf}: R^2 = {row.r2_hankel:.3f}')

    lines.extend(
        [
            '',
            '## Interpretation',
            '- Municipality-to-state aggregation removes the biggest proxy limitation from the quickstart run.',
            '- Hankel gains above the exact-DMD baseline would support continuing toward a paper-grade DMD analysis rather than stopping at the screening result.',
        ]
    )
    (ROOT / 'reports' / 'state_pipeline_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

