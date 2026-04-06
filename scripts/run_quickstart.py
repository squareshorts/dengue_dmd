from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dengue_dmd.dmd import cycles_per_year, fit_exact_dmd, mode_energy, standardize_rows
from dengue_dmd.infodengue import build_capital_panel, load_capitals, panel_from_long_form


FIGURE_DIR = ROOT / "reports" / "figures"
RAW_DIR = ROOT / "data" / "raw"


MACROREGION_COLORS = {
    "North": "#1b9e77",
    "Northeast": "#d95f02",
    "Center-West": "#7570b3",
    "Southeast": "#e7298a",
    "South": "#66a61e",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the dengue DMD quickstart.")
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Refetch the raw InfoDengue capital series instead of using the cached CSV.",
    )
    return parser.parse_args()


def ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def cache_path(start_year: int, end_year: int) -> Path:
    return RAW_DIR / f"infodengue_capitals_{start_year}_{end_year}.csv"


def get_long_data(capitals: pd.DataFrame, start_year: int, end_year: int, refresh: bool) -> pd.DataFrame:
    raw_path = cache_path(start_year, end_year)
    if raw_path.exists() and not refresh:
        frame = pd.read_csv(raw_path, parse_dates=["data_iniSE"], dtype={"uf": str})
        return frame

    frame = build_capital_panel(capitals=capitals, start_year=start_year, end_year=end_year)
    frame.to_csv(raw_path, index=False)
    return frame


def choose_annual_mode(frequencies: np.ndarray, energies: np.ndarray, omega: np.ndarray) -> int:
    positive = np.where(np.imag(omega) > 0)[0]
    if len(positive) == 0:
        return int(np.argmin(np.abs(frequencies - 1.0)))

    candidates = positive[np.argsort(np.abs(frequencies[positive] - 1.0))]
    narrow_band = [idx for idx in candidates if 0.5 <= frequencies[idx] <= 1.5]
    pool = np.array(narrow_band if narrow_band else candidates[: min(3, len(candidates))], dtype=int)
    return int(pool[np.argmax(energies[pool])])


def wrapped_weeks(phases: np.ndarray) -> np.ndarray:
    reference = phases[0]
    centered = np.angle(np.exp(1j * (phases - reference)))
    return centered * 52.0 / (2.0 * np.pi)


def plot_eigenvalues(eigvals: np.ndarray, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    theta = np.linspace(0, 2 * np.pi, 512)
    ax.plot(np.cos(theta), np.sin(theta), linestyle="--", color="0.75", linewidth=1)
    ax.scatter(eigvals.real, eigvals.imag, s=60, color="#1f77b4")
    ax.axhline(0.0, color="0.85", linewidth=1)
    ax.axvline(0.0, color="0.85", linewidth=1)
    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.set_title("DMD Eigenvalue Spectrum")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_phase_bars(phase_frame: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    colors = [MACROREGION_COLORS[region] for region in phase_frame["macroregion"]]
    ax.bar(phase_frame["uf"], phase_frame["phase_weeks"], color=colors)
    ax.axhline(0.0, color="0.2", linewidth=1)
    ax.set_ylabel("Phase relative to first state (weeks)")
    ax.set_title("Annual-Like DMD Mode Phase Ordering")
    ax.tick_params(axis="x", rotation=45)
    legend_handles = [
        plt.Line2D([0], [0], color=color, lw=6, label=region)
        for region, color in MACROREGION_COLORS.items()
    ]
    ax.legend(handles=legend_handles, title="Macroregion", frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_reconstruction(
    panel: pd.DataFrame,
    reconstruction: np.ndarray,
    output_path: Path,
    selected_ufs: list[str],
) -> None:
    weeks = panel.columns.astype(str)
    fig, axes = plt.subplots(len(selected_ufs), 1, figsize=(12, 8), sharex=True)
    if len(selected_ufs) == 1:
        axes = [axes]

    for ax, uf in zip(axes, selected_ufs):
        idx = panel.index.get_loc(uf)
        ax.plot(weeks, panel.loc[uf].to_numpy(), color="#4c78a8", linewidth=1.2, label="Observed")
        ax.plot(weeks, reconstruction[idx], color="#f58518", linewidth=1.0, label="DMD")
        ax.set_title(uf)
        ax.grid(alpha=0.2)

    axes[0].legend(frameon=False, ncol=2)
    tick_step = max(1, len(weeks) // 10)
    axes[-1].set_xticks(np.arange(0, len(weeks), tick_step))
    axes[-1].set_xticklabels(weeks[::tick_step], rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ensure_dirs()

    capitals = load_capitals(ROOT / "data" / "geo" / "state_capitals.csv")
    long_data = get_long_data(capitals, args.start_year, args.end_year, args.refresh)
    long_data = long_data[(long_data["data_iniSE"].dt.year >= args.start_year) & (long_data["data_iniSE"].dt.year <= args.end_year)]

    panel = panel_from_long_form(long_data, capitals)
    total_weeks_before_drop = panel.shape[1]
    panel = panel.dropna(axis=1)
    if panel.empty:
        raise RuntimeError("No complete weeks remained after dropping missing values.")

    standardized, means, stds = standardize_rows(panel.to_numpy(dtype=float))
    result = fit_exact_dmd(standardized, rank=args.rank)
    energies = mode_energy(result)
    freqs = cycles_per_year(result)
    annual_mode_idx = choose_annual_mode(freqs, energies, result.omega)

    reconstructed_incidence = (result.reconstruction * stds) + means
    observed = panel.to_numpy(dtype=float)
    ss_res = np.sum((observed - reconstructed_incidence) ** 2, axis=1)
    ss_tot = np.sum((observed - observed.mean(axis=1, keepdims=True)) ** 2, axis=1)
    r2 = 1.0 - (ss_res / ss_tot)

    phase_values = np.angle(result.modes[:, annual_mode_idx])
    phase_frame = capitals.set_index("uf").loc[panel.index].reset_index()
    phase_frame["phase_weeks"] = wrapped_weeks(phase_values)
    phase_frame = phase_frame.sort_values("phase_weeks").reset_index(drop=True)
    phase_frame["annual_mode_magnitude"] = np.abs(result.modes[:, annual_mode_idx])

    fit_metrics = capitals.set_index("uf").loc[panel.index].reset_index()
    fit_metrics["r2"] = r2
    fit_metrics["mean_incidence"] = observed.mean(axis=1)
    fit_metrics.to_csv(ROOT / "reports" / "state_fit_metrics.csv", index=False)
    phase_frame.to_csv(ROOT / "reports" / "annual_mode_phase.csv", index=False)

    plot_eigenvalues(result.eigvals, FIGURE_DIR / "eigenvalue_spectrum.png")
    plot_phase_bars(phase_frame, FIGURE_DIR / "annual_mode_phase.png")
    plot_reconstruction(
        panel=panel,
        reconstruction=reconstructed_incidence,
        output_path=FIGURE_DIR / "reconstruction_examples.png",
        selected_ufs=["AM", "CE", "RJ", "SP"],
    )

    annual_mode = {
        "index": annual_mode_idx,
        "cycles_per_year": float(freqs[annual_mode_idx]),
        "energy": float(energies[annual_mode_idx]),
        "eigenvalue_real": float(np.real(result.eigvals[annual_mode_idx])),
        "eigenvalue_imag": float(np.imag(result.eigvals[annual_mode_idx])),
    }

    summary = {
        "study_window": f"{args.start_year}-{args.end_year}",
        "locations": int(panel.shape[0]),
        "complete_weeks": int(panel.shape[1]),
        "weeks_dropped_for_missingness": int(total_weeks_before_drop - panel.shape[1]),
        "rank_used": int(result.rank),
        "annual_mode": annual_mode,
        "median_r2": float(np.median(r2)),
        "mean_r2": float(np.mean(r2)),
        "best_fit_uf": str(fit_metrics.sort_values('r2', ascending=False).iloc[0]["uf"]),
        "worst_fit_uf": str(fit_metrics.sort_values('r2', ascending=True).iloc[0]["uf"]),
    }

    (ROOT / "reports" / "quickstart_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    top_phase = phase_frame.iloc[:5][["uf", "phase_weeks"]]
    bottom_phase = phase_frame.iloc[-5:][["uf", "phase_weeks"]]
    top_fit = fit_metrics.sort_values("r2", ascending=False).head(5)[["uf", "r2"]]
    bottom_fit = fit_metrics.sort_values("r2", ascending=True).head(5)[["uf", "r2"]]

    report_lines = [
        "# Dengue DMD Quickstart Summary",
        "",
        "## Setup",
        f"- Proxy panel: 27 Brazilian state capitals",
        f"- Signal: weekly InfoDengue estimated incidence per 100k (`p_inc100k`)",
        f"- Study window: {args.start_year}-{args.end_year}",
        f"- Complete weeks retained: {panel.shape[1]}",
        f"- Weeks dropped for missingness: {total_weeks_before_drop - panel.shape[1]}",
        f"- DMD rank used: {result.rank}",
        "",
        "## First-pass read",
        f"- Annual-like mode frequency: {freqs[annual_mode_idx]:.2f} cycles/year",
        f"- Annual-like mode energy score: {energies[annual_mode_idx]:.3f}",
        f"- Mean reconstruction R^2 across capitals: {np.mean(r2):.3f}",
        f"- Median reconstruction R^2 across capitals: {np.median(r2):.3f}",
        "",
        "## Earliest annual-mode phases",
    ]

    for row in top_phase.itertuples(index=False):
        report_lines.append(f"- {row.uf}: {row.phase_weeks:.2f} weeks")

    report_lines.extend(["", "## Latest annual-mode phases"])
    for row in bottom_phase.itertuples(index=False):
        report_lines.append(f"- {row.uf}: {row.phase_weeks:.2f} weeks")

    report_lines.extend(["", "## Best reconstruction fits"])
    for row in top_fit.itertuples(index=False):
        report_lines.append(f"- {row.uf}: R^2 = {row.r2:.3f}")

    report_lines.extend(["", "## Weakest reconstruction fits"])
    for row in bottom_fit.itertuples(index=False):
        report_lines.append(f"- {row.uf}: R^2 = {row.r2:.3f}")

    report_lines.extend(
        [
            "",
            "## Interpretation",
            "- If the annual-like mode is stable and phase ordering clusters by macroregion, that is a good sign for a paper-grade state aggregation follow-up.",
            "- Treat this run as a screening exercise, not final epidemiological inference, because capitals are a proxy for state burden.",
        ]
    )

    (ROOT / "reports" / "quickstart_summary.md").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
