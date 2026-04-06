from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14, 'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 13, 'figure.titlesize': 18})
import requests
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dengue_dmd.baselines import (
    corr_by_row,
    harmonic_regression_next,
    r2_by_row,
    rmse_by_row,
    seasonal_autoregression_next,
    seasonal_climatology_next,
    seasonal_naive_next,
)
from dengue_dmd.dmd import (
    bootstrap_spod_frequency_mode,
    cycles_per_year,
    fit_exact_dmd,
    fit_hankel_dmd,
    fit_spod,
    mode_energy,
    nearest_spod_frequency_index,
    recursive_exact_forecast,
    recursive_hankel_forecast,
    standardize_rows,
)
from dengue_dmd.geo import load_or_fetch_municipalities
from dengue_dmd.official import aggregate_official_year, build_state_code_map, download_official_year

FIGURE_DIR = ROOT / 'reports' / 'figures'
PROCESSED_DIR = ROOT / 'data' / 'processed'
RAW_OFFICIAL_DIR = ROOT / 'data' / 'raw' / 'opendatasus_dengue'
GEO_DIR = ROOT / 'data' / 'geo'
STATE_GEOJSON_CACHE = GEO_DIR / 'ibge_states_minimal.geojson'
IBGE_STATES_GEOJSON_URL = 'https://servicodados.ibge.gov.br/api/v3/malhas/paises/BR?intrarregiao=UF&qualidade=minima&formato=application/vnd.geo+json'
RNG_SEED = 42

MACROREGION_COLORS = {
    'North': '#1b9e77',
    'Northeast': '#d95f02',
    'Center-West': '#7570b3',
    'Southeast': '#e7298a',
    'South': '#66a61e',
}

STATE_LABEL_OFFSETS = {
    'DF': (0.6, -0.2),
    'RJ': (0.9, -0.15),
    'ES': (0.7, 0.0),
    'SE': (0.5, -0.15),
    'AL': (0.45, 0.0),
    'PB': (0.5, 0.12),
    'RN': (0.55, 0.28),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run submission-strengthening analyses for the dengue DMD study.')
    parser.add_argument('--data-path', default=str(PROCESSED_DIR / 'infodengue_states_2015_2024.csv'))
    parser.add_argument('--start-year', type=int, default=2015)
    parser.add_argument('--end-year', type=int, default=2024)
    parser.add_argument('--eval-start-year', type=int, default=2020)
    parser.add_argument('--exact-rank', type=int, default=12)
    parser.add_argument('--hankel-rank-current', type=int, default=12)
    parser.add_argument('--hankel-delay-current', type=int, default=26)
    parser.add_argument('--hankel-rank-seasonal', type=int, default=16)
    parser.add_argument('--hankel-delay-seasonal', type=int, default=52)
    parser.add_argument('--phase-threshold', type=float, default=0.15)
    parser.add_argument('--phase-max-freq-error', type=float, default=0.1)
    parser.add_argument('--bootstrap-samples', type=int, default=4000)
    parser.add_argument('--spatial-permutations', type=int, default=4000)
    parser.add_argument('--spod-segment-length', type=int, default=104)
    parser.add_argument('--spod-overlap', type=int, default=52)
    parser.add_argument('--spod-target-frequency', type=float, default=1.0)
    parser.add_argument('--spod-transform', choices=['identity', 'log1p'], default='log1p')
    parser.add_argument('--preseason-weeks', type=int, default=12)
    parser.add_argument('--serotype-min-typed', type=int, default=25)
    parser.add_argument('--refresh-climate', action='store_true')
    parser.add_argument('--refresh-serotype', action='store_true')
    parser.add_argument('--onset-threshold-primary', type=float, default=0.20)
    parser.add_argument('--onset-threshold-secondary', type=float, default=0.25)
    parser.add_argument('--refresh-official', action='store_true')
    parser.add_argument('--refresh-geojson', action='store_true')
    return parser.parse_args()


def ensure_dirs() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RAW_OFFICIAL_DIR.mkdir(parents=True, exist_ok=True)
    GEO_DIR.mkdir(parents=True, exist_ok=True)


def apply_transform(matrix: np.ndarray, transform: str) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    if transform == 'identity':
        return values.copy()
    if transform == 'log1p':
        return np.log1p(np.clip(values, a_min=0.0, a_max=None))
    raise ValueError(f'Unsupported transform: {transform}')


def invert_transform(matrix: np.ndarray, transform: str) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    if transform == 'identity':
        return np.clip(values, a_min=0.0, a_max=None)
    if transform == 'log1p':
        return np.clip(np.expm1(values), a_min=0.0, a_max=None)
    raise ValueError(f'Unsupported transform: {transform}')


def parse_window(window: str) -> tuple[int, int]:
    start_str, end_str = window.split('-', maxsplit=1)
    return int(start_str), int(end_str)


def build_panel(long_data: pd.DataFrame, state_order: pd.DataFrame, start_year: int, end_year: int, value_col: str) -> pd.DataFrame:
    subset = long_data[(long_data['data_iniSE'].dt.year >= start_year) & (long_data['data_iniSE'].dt.year <= end_year)].copy()
    panel = (
        subset.pivot(index='uf', columns='SE', values=value_col)
        .reindex(state_order['uf'])
        .sort_index(axis=1)
        .dropna(axis=1)
    )
    return panel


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

def wrapped_week_difference(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_rad = np.asarray(left, dtype=float) * (2.0 * np.pi / 52.0)
    right_rad = np.asarray(right, dtype=float) * (2.0 * np.pi / 52.0)
    return np.angle(np.exp(1j * (left_rad - right_rad))) * 52.0 / (2.0 * np.pi)


def load_or_fetch_state_geojson(cache_path: Path, refresh: bool = False) -> dict:
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding='utf-8'))

    response = requests.get(IBGE_STATES_GEOJSON_URL, timeout=120)
    response.raise_for_status()
    cache_path.write_text(response.text, encoding='utf-8')
    return response.json()



def compute_state_centroids(geojson: dict, state_code_to_uf: dict[str, str]) -> pd.DataFrame:
    rows = []
    for feature in geojson['features']:
        state_code = str(feature.get('properties', {}).get('codarea', '')).zfill(2)
        uf = state_code_to_uf.get(state_code)
        if uf is None:
            continue
        geometry = feature['geometry']
        if geometry['type'] == 'Polygon':
            polygons = [geometry['coordinates']]
        elif geometry['type'] == 'MultiPolygon':
            polygons = geometry['coordinates']
        else:
            continue
        best_ring = None
        best_area = -1.0
        for polygon in polygons:
            if polygon and polygon[0]:
                ring = np.asarray(polygon[0], dtype=float)
                area = abs(np.ptp(ring[:, 0]) * np.ptp(ring[:, 1]))
                if area > best_area:
                    best_ring = ring
                    best_area = area
        if best_ring is None:
            continue
        rows.append(
            {
                'uf': uf,
                'longitude': float(best_ring[:, 0].mean()),
                'latitude': float(best_ring[:, 1].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values('uf').reset_index(drop=True)



def haversine_distance_matrix(latitudes: np.ndarray, longitudes: np.ndarray) -> np.ndarray:
    lat_rad = np.radians(np.asarray(latitudes, dtype=float))
    lon_rad = np.radians(np.asarray(longitudes, dtype=float))
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(np.clip(1.0 - a, 0.0, None)))
    return 6371.0 * c


def build_inverse_distance_weights(distance_km: np.ndarray) -> np.ndarray:
    weights = np.zeros_like(distance_km, dtype=float)
    with np.errstate(divide='ignore'):
        np.divide(1.0, distance_km, out=weights, where=distance_km > 0.0)
    np.fill_diagonal(weights, 0.0)
    row_sums = weights.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    return weights / row_sums


def permutation_moran_i(
    values: np.ndarray,
    weights: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float, np.ndarray]:
    vector = np.asarray(values, dtype=float)
    centered = vector - np.nanmean(vector)
    denominator = float(np.dot(centered, centered))
    if denominator == 0.0:
        raise ValueError('Moran statistics require non-zero variance.')
    s0 = float(weights.sum())
    observed = float((vector.size / s0) * (centered @ weights @ centered) / denominator)
    draws = np.empty(permutations, dtype=float)
    for idx in range(permutations):
        permuted = rng.permutation(centered)
        draws[idx] = float((vector.size / s0) * (permuted @ weights @ permuted) / denominator)
    p_value = float((np.count_nonzero(draws >= observed) + 1.0) / (permutations + 1.0))
    return observed, p_value, draws


def phase_difference_matrix(values: np.ndarray) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    return np.abs(wrapped_week_difference(vector[:, None], vector[None, :]))


def absolute_difference_matrix(values: np.ndarray) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    return np.abs(vector[:, None] - vector[None, :])


def permutation_distance_decay(
    distance_km: np.ndarray,
    values: np.ndarray,
    difference_builder,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float, np.ndarray]:
    upper = np.triu_indices(len(values), k=1)
    distance_vector = distance_km[upper]
    observed_difference = difference_builder(values)[upper]
    observed = float(np.corrcoef(distance_vector, observed_difference)[0, 1])
    draws = np.empty(permutations, dtype=float)
    for idx in range(permutations):
        permuted_values = rng.permutation(values)
        permuted_difference = difference_builder(permuted_values)[upper]
        draws[idx] = float(np.corrcoef(distance_vector, permuted_difference)[0, 1])
    p_value = float((np.count_nonzero(draws >= observed) + 1.0) / (permutations + 1.0))
    return observed, p_value, draws


def format_permutation_p_value(p_value: float) -> str:
    if p_value < 0.001:
        return '<0.001'
    return f'{p_value:.3f}'


def compute_spatial_inference_outputs(
    phase_summary: pd.DataFrame,
    phase_onset: pd.DataFrame,
    state_centroids: pd.DataFrame,
    permutations: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = (
        phase_summary[['uf', 'state', 'macroregion', 'mean_phase_weeks']]
        .merge(phase_onset[['uf', 'median_week_20pct']], on='uf', how='inner')
        .merge(state_centroids[['uf', 'latitude', 'longitude']], on='uf', how='inner')
        .sort_values('uf')
        .reset_index(drop=True)
    )
    distance_km = haversine_distance_matrix(frame['latitude'].to_numpy(), frame['longitude'].to_numpy())
    weights = build_inverse_distance_weights(distance_km)
    rng = np.random.default_rng(RNG_SEED)

    phase_moran, phase_moran_p, phase_moran_draws = permutation_moran_i(
        frame['mean_phase_weeks'].to_numpy(),
        weights,
        permutations,
        rng,
    )
    onset_moran, onset_moran_p, onset_moran_draws = permutation_moran_i(
        frame['median_week_20pct'].to_numpy(),
        weights,
        permutations,
        rng,
    )
    phase_decay, phase_decay_p, phase_decay_draws = permutation_distance_decay(
        distance_km,
        frame['mean_phase_weeks'].to_numpy(),
        phase_difference_matrix,
        permutations,
        rng,
    )
    onset_decay, onset_decay_p, onset_decay_draws = permutation_distance_decay(
        distance_km,
        frame['median_week_20pct'].to_numpy(),
        absolute_difference_matrix,
        permutations,
        rng,
    )

    upper = np.triu_indices(frame.shape[0], k=1)
    pairwise = pd.DataFrame(
        {
            'uf_left': frame['uf'].to_numpy()[upper[0]],
            'uf_right': frame['uf'].to_numpy()[upper[1]],
            'distance_km': distance_km[upper],
            'abs_phase_diff_weeks': phase_difference_matrix(frame['mean_phase_weeks'].to_numpy())[upper],
            'abs_onset_diff_weeks': absolute_difference_matrix(frame['median_week_20pct'].to_numpy())[upper],
        }
    )

    scatter = frame.copy()
    scatter['phase_z'] = _standardize(scatter['mean_phase_weeks'])
    scatter['phase_spatial_lag_z'] = weights @ scatter['phase_z'].to_numpy(dtype=float)
    scatter['onset_z'] = _standardize(scatter['median_week_20pct'])
    scatter['onset_spatial_lag_z'] = weights @ scatter['onset_z'].to_numpy(dtype=float)

    summary = pd.DataFrame(
        [
            {
                'metric': 'phase_global_moran_i',
                'estimate': phase_moran,
                'null_low': float(np.quantile(phase_moran_draws, 0.025)),
                'null_high': float(np.quantile(phase_moran_draws, 0.975)),
                'p_permutation': phase_moran_p,
                'permutations': permutations,
                'units': 'statistic',
                'note': 'Global Moran\'s I for mean wrapped DMD phase using row-standardized inverse-distance centroid weights.',
            },
            {
                'metric': 'phase_distance_decay_correlation',
                'estimate': phase_decay,
                'null_low': float(np.quantile(phase_decay_draws, 0.025)),
                'null_high': float(np.quantile(phase_decay_draws, 0.975)),
                'p_permutation': phase_decay_p,
                'permutations': permutations,
                'units': 'correlation',
                'note': 'Permutation matrix correlation between centroid distance and absolute wrapped DMD phase difference.',
            },
            {
                'metric': 'official_onset_global_moran_i',
                'estimate': onset_moran,
                'null_low': float(np.quantile(onset_moran_draws, 0.025)),
                'null_high': float(np.quantile(onset_moran_draws, 0.975)),
                'p_permutation': onset_moran_p,
                'permutations': permutations,
                'units': 'statistic',
                'note': 'Global Moran\'s I for the median official week reaching 20% of annual burden.',
            },
            {
                'metric': 'official_onset_distance_decay_correlation',
                'estimate': onset_decay,
                'null_low': float(np.quantile(onset_decay_draws, 0.025)),
                'null_high': float(np.quantile(onset_decay_draws, 0.975)),
                'p_permutation': onset_decay_p,
                'permutations': permutations,
                'units': 'correlation',
                'note': 'Permutation matrix correlation between centroid distance and absolute onset-timing difference.',
            },
        ]
    )
    return summary, pairwise, scatter


def load_or_fetch_state_daily_climate(
    state_centroids: pd.DataFrame,
    start_year: int,
    end_year: int,
    refresh: bool = False,
) -> pd.DataFrame:
    cache_path = PROCESSED_DIR / f'open_meteo_state_daily_{start_year}_{end_year}.csv'
    partial_path = PROCESSED_DIR / f'open_meteo_state_daily_{start_year}_{end_year}_partial.csv'
    if cache_path.exists() and not refresh:
        return pd.read_csv(cache_path, parse_dates=['date'])

    start_date = f'{start_year}-01-01'
    end_date = f'{end_year}-12-31'
    if refresh:
        partial_rows = []
    elif partial_path.exists():
        partial_rows = [pd.read_csv(partial_path, parse_dates=['date'])]
    else:
        partial_rows = []
    completed = set()
    if partial_rows:
        completed = set(partial_rows[0]['uf'].dropna().astype(str).unique().tolist())

    all_rows = list(partial_rows)
    for row in state_centroids.itertuples(index=False):
        if row.uf in completed:
            continue
        params = {
            'latitude': row.latitude,
            'longitude': row.longitude,
            'start_date': start_date,
            'end_date': end_date,
            'daily': 'temperature_2m_mean,precipitation_sum',
            'timezone': 'America/Sao_Paulo',
        }
        response = None
        for attempt in range(6):
            response = requests.get(
                'https://archive-api.open-meteo.com/v1/archive',
                params=params,
                timeout=120,
            )
            if response.status_code != 429:
                response.raise_for_status()
                break
            retry_after = response.headers.get('Retry-After')
            if retry_after is not None:
                try:
                    wait_seconds = float(retry_after)
                except ValueError:
                    wait_seconds = 0.0
            else:
                wait_seconds = min(60.0, 5.0 * (attempt + 1))
            time.sleep(wait_seconds)
        else:
            assert response is not None
            response.raise_for_status()

        payload = response.json().get('daily', {})
        frame = pd.DataFrame(
            {
                'date': pd.to_datetime(payload.get('time', [])),
                'temperature_2m_mean': pd.to_numeric(payload.get('temperature_2m_mean', []), errors='coerce'),
                'precipitation_sum': pd.to_numeric(payload.get('precipitation_sum', []), errors='coerce'),
            }
        )
        frame['uf'] = row.uf
        all_rows.append(frame)
        completed.add(row.uf)
        pd.concat(all_rows, ignore_index=True).to_csv(partial_path, index=False)
        time.sleep(1.0)

    climate = pd.concat(all_rows, ignore_index=True)
    climate.to_csv(cache_path, index=False)
    if partial_path.exists():
        partial_path.unlink()
    return climate


def summarize_state_year_climate(climate_daily: pd.DataFrame, preseason_weeks: int) -> pd.DataFrame:
    frame = climate_daily.copy()
    frame['analysis_year'] = frame['date'].dt.year
    frame['epiweek'] = frame['date'].dt.strftime('%V').astype(int)
    preseason = frame[frame['epiweek'] <= preseason_weeks].copy()
    summary = (
        preseason.groupby(['analysis_year', 'uf'], as_index=False)
        .agg(
            preseason_temp_mean=('temperature_2m_mean', 'mean'),
            preseason_precip_total=('precipitation_sum', 'sum'),
            preseason_days=('date', 'size'),
        )
        .sort_values(['analysis_year', 'uf'])
        .reset_index(drop=True)
    )
    return summary


def coerce_state_codes_from_chunk(chunk: pd.DataFrame) -> pd.Series:
    uf_code = pd.to_numeric(chunk['SG_UF'], errors='coerce')
    state_codes = pd.Series(pd.NA, index=chunk.index, dtype='string')
    valid_uf = uf_code.notna()
    if valid_uf.any():
        state_codes.loc[valid_uf] = uf_code.loc[valid_uf].astype(int).astype(str).str.zfill(2)
    mun_code = (
        chunk['ID_MN_RESI']
        .astype('string')
        .str.extract(r'(\d+)')[0]
        .str.zfill(6)
        .str[:2]
    )
    return state_codes.fillna(mun_code)


def load_or_build_serotype_state_year(
    years: list[int],
    municipalities: pd.DataFrame,
    refresh: bool = False,
) -> pd.DataFrame:
    cache_path = PROCESSED_DIR / f'opendatasus_dengue_serotype_state_year_{years[0]}_{years[-1]}.csv'
    if cache_path.exists() and not refresh:
        return pd.read_csv(cache_path)

    state_code_to_uf = build_state_code_map(municipalities)
    rows = []
    for year in years:
        zip_path = download_official_year(year, RAW_OFFICIAL_DIR, refresh=False)
        total_by_uf = {}
        typed_by_uf = {}
        serotype_counts = {}
        for chunk in pd.read_csv(
            zip_path,
            compression='zip',
            encoding='latin1',
            usecols=['NU_ANO', 'SG_UF', 'ID_MN_RESI', 'CLASSI_FIN', 'SOROTIPO'],
            dtype='string',
            chunksize=250000,
            low_memory=True,
        ):
            nu_ano = pd.to_numeric(chunk['NU_ANO'], errors='coerce')
            chunk = chunk.loc[nu_ano == year].copy()
            if chunk.empty:
                continue
            classi_fin = pd.to_numeric(chunk['CLASSI_FIN'], errors='coerce')
            chunk = chunk.loc[~classi_fin.isin([5, 8, 13])].copy()
            if chunk.empty:
                continue

            state_codes = coerce_state_codes_from_chunk(chunk)
            ufs = state_codes.map(state_code_to_uf)
            valid_state = ufs.notna()
            if not valid_state.any():
                continue

            valid_ufs = ufs.loc[valid_state].astype(str)
            state_counts = valid_ufs.value_counts()
            for uf, count in state_counts.items():
                total_by_uf[uf] = total_by_uf.get(uf, 0) + int(count)

            serotype = pd.to_numeric(chunk['SOROTIPO'], errors='coerce')
            typed_mask = valid_state & serotype.isin([1, 2, 3, 4])
            if not typed_mask.any():
                continue
            typed_ufs = ufs.loc[typed_mask].astype(str)
            typed_counts = typed_ufs.value_counts()
            for uf, count in typed_counts.items():
                typed_by_uf[uf] = typed_by_uf.get(uf, 0) + int(count)

            typed_frame = pd.DataFrame(
                {
                    'uf': typed_ufs.to_numpy(),
                    'serotype': serotype.loc[typed_mask].astype(int).to_numpy(),
                }
            )
            grouped = typed_frame.groupby(['uf', 'serotype']).size()
            for (uf, serotype_id), count in grouped.items():
                serotype_counts[(uf, int(serotype_id))] = serotype_counts.get((uf, int(serotype_id)), 0) + int(count)

        for uf, total in sorted(total_by_uf.items()):
            typed = int(typed_by_uf.get(uf, 0))
            counts = {serotype_id: int(serotype_counts.get((uf, serotype_id), 0)) for serotype_id in [1, 2, 3, 4]}
            dominant = 0 if typed == 0 else max(counts, key=counts.get)
            row = {
                'analysis_year': year,
                'uf': uf,
                'probable_cases_total': int(total),
                'typed_cases': typed,
                'typed_fraction': typed / total if total else np.nan,
                'dominant_serotype': int(dominant),
            }
            for serotype_id in [1, 2, 3, 4]:
                row[f'serotype_{serotype_id}_count'] = counts[serotype_id]
                row[f'serotype_{serotype_id}_share'] = counts[serotype_id] / typed if typed else np.nan
            rows.append(row)

    summary = pd.DataFrame(rows).sort_values(['analysis_year', 'uf']).reset_index(drop=True)
    summary.to_csv(cache_path, index=False)
    return summary


def _fit_lstsq(design: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    design = np.asarray(design, dtype=float)
    target = np.asarray(target, dtype=float)
    matrix = np.column_stack([np.ones(design.shape[0]), design])
    coef, _, _, _ = np.linalg.lstsq(matrix, target, rcond=None)
    fitted = matrix @ coef
    residual = target - fitted
    sse = float(np.sum(residual ** 2))
    return coef, fitted, residual, sse


def _standardize(values: pd.Series | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    mean = float(np.nanmean(array))
    std = float(np.nanstd(array))
    if not np.isfinite(std) or std == 0.0:
        std = 1.0
    return (array - mean) / std


def prepare_phase_control_dataset(
    onset_yearly: pd.DataFrame,
    phase_summary: pd.DataFrame,
    climate_summary: pd.DataFrame,
    serotype_summary: pd.DataFrame,
    state_order: pd.DataFrame,
    serotype_min_typed: int,
) -> pd.DataFrame:
    frame = onset_yearly.merge(
        phase_summary[['uf', 'mean_phase_weeks']],
        on='uf',
        how='left',
    )
    frame = frame.merge(climate_summary, on=['analysis_year', 'uf'], how='left')
    frame = frame.merge(serotype_summary, on=['analysis_year', 'uf'], how='left')
    frame = frame.merge(state_order[['uf', 'macroregion']], on='uf', how='left', suffixes=('', '_state'))
    frame['serotype_control'] = 'Unknown'
    informative = frame['typed_cases'].fillna(0) >= serotype_min_typed
    for serotype_id in [1, 2, 3, 4]:
        mask = informative & (frame['dominant_serotype'] == serotype_id)
        frame.loc[mask, 'serotype_control'] = f'DENV{serotype_id}'
    frame['preseason_temp_std'] = _standardize(frame['preseason_temp_mean'])
    frame['preseason_precip_std'] = _standardize(np.log1p(frame['preseason_precip_total']))
    frame['typed_fraction_std'] = _standardize(frame['typed_fraction'].fillna(0.0))
    frame['phase_std'] = _standardize(frame['mean_phase_weeks'])
    return frame


def build_phase_control_design(frame: pd.DataFrame, year_categories: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    serotype = pd.Categorical(frame['serotype_control'], categories=['DENV1', 'DENV2', 'DENV3', 'DENV4', 'Unknown'])
    serotype_dummies = pd.get_dummies(serotype, prefix='serotype', drop_first=True, dtype=float)
    year_dummies = pd.get_dummies(pd.Categorical(frame['analysis_year'], categories=year_categories), prefix='year', drop_first=True, dtype=float)
    controls = pd.concat(
        [
            frame[['preseason_temp_std', 'preseason_precip_std', 'typed_fraction_std']].reset_index(drop=True),
            serotype_dummies.reset_index(drop=True),
            year_dummies.reset_index(drop=True),
        ],
        axis=1,
    )
    phase = frame[['phase_std']].to_numpy(dtype=float)
    outcome = frame['week_20pct'].to_numpy(dtype=float)
    return phase, controls.to_numpy(dtype=float), outcome, controls.columns.tolist()


def run_phase_climate_serotype_controls(
    onset_yearly: pd.DataFrame,
    phase_summary: pd.DataFrame,
    climate_summary: pd.DataFrame,
    serotype_summary: pd.DataFrame,
    state_order: pd.DataFrame,
    bootstrap_samples: int,
    serotype_min_typed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = prepare_phase_control_dataset(
        onset_yearly=onset_yearly,
        phase_summary=phase_summary,
        climate_summary=climate_summary,
        serotype_summary=serotype_summary,
        state_order=state_order,
        serotype_min_typed=serotype_min_typed,
    )
    frame = frame.dropna(subset=['week_20pct', 'phase_std', 'preseason_temp_std', 'preseason_precip_std']).reset_index(drop=True)
    year_categories = sorted(frame['analysis_year'].unique().tolist())
    phase, controls, outcome, control_columns = build_phase_control_design(frame, year_categories=year_categories)

    unadjusted_coef, _, _, unadjusted_sse = _fit_lstsq(phase, outcome)
    full_design = np.column_stack([phase, controls])
    full_coef, _, outcome_residual, full_sse = _fit_lstsq(full_design, outcome)
    reduced_coef, reduced_fitted, reduced_residual, reduced_sse = _fit_lstsq(controls, outcome)
    phase_on_controls_coef, phase_on_controls_fitted, phase_residual, _ = _fit_lstsq(controls, phase[:, 0])
    partial_corr = float(np.corrcoef(phase_residual, reduced_residual)[0, 1])
    partial_r2 = float(1.0 - (full_sse / reduced_sse)) if reduced_sse > 0 else np.nan

    states = sorted(frame['uf'].unique().tolist())
    rng = np.random.default_rng(RNG_SEED)
    adjusted_draws = np.zeros(bootstrap_samples, dtype=float)
    unadjusted_draws = np.zeros(bootstrap_samples, dtype=float)
    partial_corr_draws = np.zeros(bootstrap_samples, dtype=float)
    partial_r2_draws = np.zeros(bootstrap_samples, dtype=float)
    for idx in range(bootstrap_samples):
        sample_states = rng.choice(states, size=len(states), replace=True)
        sample = pd.concat([frame.loc[frame['uf'] == uf] for uf in sample_states], ignore_index=True)
        sample_phase, sample_controls, sample_outcome, _ = build_phase_control_design(sample, year_categories=year_categories)
        sample_unadjusted_coef, _, _, _ = _fit_lstsq(sample_phase, sample_outcome)
        sample_full_coef, _, _, sample_full_sse = _fit_lstsq(np.column_stack([sample_phase, sample_controls]), sample_outcome)
        _, _, sample_reduced_resid, sample_reduced_sse = _fit_lstsq(sample_controls, sample_outcome)
        _, _, sample_phase_resid, _ = _fit_lstsq(sample_controls, sample_phase[:, 0])
        unadjusted_draws[idx] = float(sample_unadjusted_coef[1])
        adjusted_draws[idx] = float(sample_full_coef[1])
        partial_corr_draws[idx] = float(np.corrcoef(sample_phase_resid, sample_reduced_resid)[0, 1])
        partial_r2_draws[idx] = float(1.0 - (sample_full_sse / sample_reduced_sse)) if sample_reduced_sse > 0 else np.nan

    summary = pd.DataFrame(
        [
            {
                'metric': 'phase_effect_unadjusted_weeks_per_sd',
                'estimate': float(unadjusted_coef[1]),
                'ci_low': float(np.nanquantile(unadjusted_draws, 0.025)),
                'ci_high': float(np.nanquantile(unadjusted_draws, 0.975)),
                'units': 'weeks per SD',
                'note': 'State-year onset week at 20% annual burden regressed on the state-level DMD phase only.',
            },
            {
                'metric': 'phase_effect_adjusted_weeks_per_sd',
                'estimate': float(full_coef[1]),
                'ci_low': float(np.nanquantile(adjusted_draws, 0.025)),
                'ci_high': float(np.nanquantile(adjusted_draws, 0.975)),
                'units': 'weeks per SD',
                'note': 'Adjusted for preseason temperature, preseason precipitation, serotype control, typed fraction, and year fixed effects.',
            },
            {
                'metric': 'phase_partial_correlation_adjusted',
                'estimate': partial_corr,
                'ci_low': float(np.nanquantile(partial_corr_draws, 0.025)),
                'ci_high': float(np.nanquantile(partial_corr_draws, 0.975)),
                'units': 'correlation',
                'note': 'Partial correlation of onset week with DMD phase after climate, serotype, and year adjustment.',
            },
            {
                'metric': 'phase_partial_r2_adjusted',
                'estimate': partial_r2,
                'ci_low': float(np.nanquantile(partial_r2_draws, 0.025)),
                'ci_high': float(np.nanquantile(partial_r2_draws, 0.975)),
                'units': 'fraction',
                'note': 'Incremental variance explained by DMD phase beyond climate, serotype, and year covariates.',
            },
            {
                'metric': 'state_years_with_informative_serotype',
                'estimate': float((frame['typed_cases'].fillna(0) >= serotype_min_typed).sum()),
                'ci_low': np.nan,
                'ci_high': np.nan,
                'units': 'state-years',
                'note': f'Dominant serotype assigned when typed cases >= {serotype_min_typed}.',
            },
            {
                'metric': 'mean_typed_fraction',
                'estimate': float(frame['typed_fraction'].fillna(0.0).mean()),
                'ci_low': np.nan,
                'ci_high': np.nan,
                'units': 'fraction',
                'note': 'Mean fraction of probable cases with typed serotype information across state-years.',
            },
        ]
    )

    frame['outcome_residual'] = reduced_residual
    frame['phase_residual'] = phase_residual
    return frame, summary


def plot_phase_control_residuals(control_frame: pd.DataFrame, summary: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    for region, subset in control_frame.groupby('macroregion'):
        ax.scatter(subset['phase_residual'], subset['outcome_residual'], color=MACROREGION_COLORS[region], alpha=0.8, s=46, label=region)
    coef = np.polyfit(control_frame['phase_residual'], control_frame['outcome_residual'], 1)
    x_values = np.linspace(float(control_frame['phase_residual'].min()), float(control_frame['phase_residual'].max()), 100)
    ax.plot(x_values, coef[0] * x_values + coef[1], color='0.3', linestyle='--', linewidth=1.2)
    phase_row = summary.loc[summary['metric'] == 'phase_effect_adjusted_weeks_per_sd'].iloc[0]
    corr_row = summary.loc[summary['metric'] == 'phase_partial_correlation_adjusted'].iloc[0]
    ax.text(
        0.03,
        0.97,
        f"Adjusted phase effect = {phase_row['estimate']:.2f} weeks/SD [{phase_row['ci_low']:.2f}, {phase_row['ci_high']:.2f}]\nPartial corr = {corr_row['estimate']:.3f} [{corr_row['ci_low']:.3f}, {corr_row['ci_high']:.3f}]",
        transform=ax.transAxes,
        va='top',
        ha='left',
        fontsize=13,
        bbox={'boxstyle': 'round,pad=0.25', 'facecolor': 'white', 'edgecolor': '0.7', 'alpha': 0.9},
    )
    ax.set_xlabel('DMD phase residual after climate, serotype, and year adjustment')
    ax.set_ylabel('Official week reaching 20% burden residual')
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)

def bootstrap_statistic(values: np.ndarray, reducer, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    estimate = float(reducer(arr))
    draws = np.zeros(n_boot, dtype=float)
    for idx in range(n_boot):
        sample = arr[rng.integers(0, arr.size, arr.size)]
        draws[idx] = float(reducer(sample))
    return estimate, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def bootstrap_xy_statistic(x: np.ndarray, y: np.ndarray, reducer, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    estimate = float(reducer(x, y))
    draws = np.zeros(n_boot, dtype=float)
    for idx in range(n_boot):
        sample_idx = rng.integers(0, x.size, x.size)
        draws[idx] = float(reducer(x[sample_idx], y[sample_idx]))
    return estimate, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def run_rolling_evaluation(
    panel: pd.DataFrame,
    state_order: pd.DataFrame,
    eval_start_year: int,
    exact_rank: int,
    hankel_rank_current: int,
    hankel_delay_current: int,
    hankel_rank_seasonal: int,
    hankel_delay_seasonal: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    observed = panel.to_numpy(dtype=float)
    weeks = panel.columns.to_numpy(dtype=int)
    eval_start_idx = int(np.where((weeks // 100) >= eval_start_year)[0][0])
    observed_test = observed[:, eval_start_idx:]
    test_weeks = weeks[eval_start_idx:]

    methods = {
        f'Exact DMD (rank {exact_rank})': np.full_like(observed_test, np.nan, dtype=float),
        f'Hankel DMD (rank {hankel_rank_current}, delay {hankel_delay_current})': np.full_like(observed_test, np.nan, dtype=float),
        f'Hankel DMD (rank {hankel_rank_seasonal}, delay {hankel_delay_seasonal})': np.full_like(observed_test, np.nan, dtype=float),
        'Seasonal climatology': np.full_like(observed_test, np.nan, dtype=float),
        'Seasonal naive (lag 52)': np.full_like(observed_test, np.nan, dtype=float),
        'Harmonic regression': np.full_like(observed_test, np.nan, dtype=float),
        'Seasonal autoregression': np.full_like(observed_test, np.nan, dtype=float),
    }

    for out_idx, train_stop in enumerate(range(eval_start_idx, observed.shape[1])):
        if out_idx % 20 == 0 or train_stop == observed.shape[1] - 1:
            print(f'Rolling evaluation step {out_idx + 1}/{observed_test.shape[1]}')

        train = observed[:, :train_stop]
        target_week = int(test_weeks[out_idx]) % 100
        methods['Seasonal climatology'][:, out_idx] = seasonal_climatology_next(train, target_week=target_week)
        methods['Seasonal naive (lag 52)'][:, out_idx] = seasonal_naive_next(train)
        methods['Harmonic regression'][:, out_idx] = harmonic_regression_next(train, step_index=train_stop)
        methods['Seasonal autoregression'][:, out_idx] = seasonal_autoregression_next(train, step_index=train_stop)

        transformed = apply_transform(train, transform='log1p')
        standardized, means, stds = standardize_rows(transformed)

        exact = fit_exact_dmd(standardized, rank=exact_rank)
        exact_pred = recursive_exact_forecast(exact, standardized[:, -1], horizon=1)[:, 0]
        methods[f'Exact DMD (rank {exact_rank})'][:, out_idx] = invert_transform((exact_pred[:, None] * stds) + means, transform='log1p')[:, 0]

        if train.shape[1] > hankel_delay_current:
            hankel_current = fit_hankel_dmd(standardized, rank=hankel_rank_current, delays=hankel_delay_current)
            current_pred = recursive_hankel_forecast(hankel_current, standardized, horizon=1)[:, 0]
            methods[f'Hankel DMD (rank {hankel_rank_current}, delay {hankel_delay_current})'][:, out_idx] = invert_transform((current_pred[:, None] * stds) + means, transform='log1p')[:, 0]

        if train.shape[1] > hankel_delay_seasonal:
            hankel_seasonal = fit_hankel_dmd(standardized, rank=hankel_rank_seasonal, delays=hankel_delay_seasonal)
            seasonal_pred = recursive_hankel_forecast(hankel_seasonal, standardized, horizon=1)[:, 0]
            methods[f'Hankel DMD (rank {hankel_rank_seasonal}, delay {hankel_delay_seasonal})'][:, out_idx] = invert_transform((seasonal_pred[:, None] * stds) + means, transform='log1p')[:, 0]

    summary_rows = []
    state_rows = []
    for method, prediction in methods.items():
        r2_scores = r2_by_row(observed_test, prediction)
        rmse_scores = rmse_by_row(observed_test, prediction)
        corr_scores = corr_by_row(observed_test, prediction)
        summary_rows.append(
            {
                'method': method,
                'mean_r2': float(np.nanmean(r2_scores)),
                'median_r2': float(np.nanmedian(r2_scores)),
                'mean_rmse': float(np.nanmean(rmse_scores)),
                'median_rmse': float(np.nanmedian(rmse_scores)),
                'mean_corr': float(np.nanmean(corr_scores)),
                'median_corr': float(np.nanmedian(corr_scores)),
            }
        )
        for row_idx, uf in enumerate(panel.index):
            state_rows.append(
                {
                    'method': method,
                    'uf': uf,
                    'state': state_order.set_index('uf').loc[uf, 'state'],
                    'macroregion': state_order.set_index('uf').loc[uf, 'macroregion'],
                    'r2': float(r2_scores[row_idx]),
                    'rmse': float(rmse_scores[row_idx]),
                    'corr': float(corr_scores[row_idx]) if np.isfinite(corr_scores[row_idx]) else np.nan,
                }
            )

    summary = pd.DataFrame(summary_rows).sort_values('mean_r2', ascending=False).reset_index(drop=True)
    state_metrics = pd.DataFrame(state_rows)
    meta = pd.DataFrame({'SE': test_weeks})
    return summary, state_metrics, methods, meta


def load_or_build_official_validation(
    years: list[int],
    municipalities: pd.DataFrame,
    state_order: pd.DataFrame,
    week_lookup: pd.DataFrame,
    populations: pd.Series,
    refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    weekly_cache = PROCESSED_DIR / f'opendatasus_dengue_state_weekly_{years[0]}_{years[-1]}.csv'
    annual_cache = PROCESSED_DIR / f'opendatasus_dengue_state_annual_{years[0]}_{years[-1]}.csv'
    diagnostics_cache = PROCESSED_DIR / f'opendatasus_dengue_diagnostics_{years[0]}_{years[-1]}.csv'

    if weekly_cache.exists() and annual_cache.exists() and diagnostics_cache.exists() and not refresh:
        weekly = pd.read_csv(weekly_cache, parse_dates=['data_iniSE'])
        annual = pd.read_csv(annual_cache)
        diagnostics = pd.read_csv(diagnostics_cache)
        return weekly, annual, diagnostics

    state_code_to_uf = build_state_code_map(municipalities)
    weekly_frames = []
    annual_frames = []
    diagnostic_rows = []

    for year in years:
        print(f'Processing official frozen series for {year}...')
        zip_path = download_official_year(year, RAW_OFFICIAL_DIR, refresh=refresh)
        weekly_year, annual_year, diagnostics = aggregate_official_year(zip_path, year, state_code_to_uf=state_code_to_uf)
        weekly_frames.append(weekly_year)
        annual_frames.append(annual_year)
        diagnostic_rows.append(diagnostics)

    weekly = pd.concat(weekly_frames, ignore_index=True)
    annual = pd.concat(annual_frames, ignore_index=True)
    diagnostics = pd.DataFrame.from_records(diagnostic_rows)

    weekly = weekly.merge(state_order, on='uf', how='left')
    weekly = weekly.merge(week_lookup, on='SE', how='left')
    weekly['official_inc100k'] = 100000.0 * weekly['official_cases'] / weekly['uf'].map(populations)
    weekly = weekly.sort_values(['analysis_year', 'uf', 'SE']).reset_index(drop=True)

    annual = annual.merge(state_order, on='uf', how='left')
    annual['official_inc100k_annual'] = 100000.0 * annual['official_cases_annual'] / annual['uf'].map(populations)
    annual = annual.sort_values(['analysis_year', 'uf']).reset_index(drop=True)

    weekly.to_csv(weekly_cache, index=False)
    annual.to_csv(annual_cache, index=False)
    diagnostics.to_csv(diagnostics_cache, index=False)
    return weekly, annual, diagnostics


def compare_with_infodengue(
    long_data: pd.DataFrame,
    official_weekly: pd.DataFrame,
    official_annual: pd.DataFrame,
    state_order: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    week_lookup = long_data[['SE', 'data_iniSE']].drop_duplicates('SE')
    info_weekly = (
        long_data[['uf', 'state', 'macroregion', 'SE', 'data_iniSE', 'casos_est', 'p_inc100k']]
        .rename(columns={'casos_est': 'infodengue_cases', 'p_inc100k': 'infodengue_inc100k'})
        .copy()
    )

    aligned = (
        official_weekly[['analysis_year', 'uf', 'state', 'macroregion', 'SE', 'data_iniSE', 'official_cases', 'official_inc100k']]
        .merge(info_weekly, on=['uf', 'state', 'macroregion', 'SE', 'data_iniSE'], how='inner')
        .sort_values(['uf', 'SE'])
        .reset_index(drop=True)
    )

    weekly_metrics = []
    for row in state_order.itertuples(index=False):
        subset = aligned[aligned['uf'] == row.uf].sort_values('SE')
        if subset.empty:
            continue
        corr = float(np.corrcoef(subset['official_cases'], subset['infodengue_cases'])[0, 1])
        standardized_official = (subset['official_cases'] - subset['official_cases'].mean()) / subset['official_cases'].std(ddof=0)
        standardized_info = (subset['infodengue_cases'] - subset['infodengue_cases'].mean()) / subset['infodengue_cases'].std(ddof=0)
        shape_r2 = float(1.0 - np.sum((standardized_official - standardized_info) ** 2) / np.sum((standardized_official - standardized_official.mean()) ** 2))
        scale_ratio = float(subset['infodengue_cases'].sum() / subset['official_cases'].sum()) if subset['official_cases'].sum() > 0 else np.nan
        weekly_metrics.append(
            {
                'uf': row.uf,
                'state': row.state,
                'macroregion': row.macroregion,
                'weekly_case_corr': corr,
                'weekly_shape_r2': shape_r2,
                'total_scale_ratio_infodengue_to_official': scale_ratio,
            }
        )
    weekly_metrics = pd.DataFrame(weekly_metrics).sort_values('weekly_case_corr', ascending=False).reset_index(drop=True)

    info_annual = long_data.copy()
    info_annual['analysis_year'] = info_annual['data_iniSE'].dt.year
    info_annual = (
        info_annual.groupby(['analysis_year', 'uf', 'state', 'macroregion'], as_index=False)
        .agg(infodengue_cases_annual=('casos_est', 'sum'), infodengue_inc100k_annual=('p_inc100k', 'sum'))
    )

    annual_compare = official_annual.merge(info_annual, on=['analysis_year', 'uf', 'state', 'macroregion'], how='inner')

    peak_official = (
        official_weekly.sort_values(['analysis_year', 'uf', 'official_cases', 'SE'], ascending=[True, True, False, True])
        .drop_duplicates(['analysis_year', 'uf'])
        [['analysis_year', 'uf', 'SE', 'data_iniSE']]
        .rename(columns={'SE': 'official_peak_se', 'data_iniSE': 'official_peak_date'})
    )
    peak_info = (
        info_weekly.copy()
        .assign(analysis_year=lambda x: x['data_iniSE'].dt.year)
        .sort_values(['analysis_year', 'uf', 'infodengue_cases', 'SE'], ascending=[True, True, False, True])
        .drop_duplicates(['analysis_year', 'uf'])
        [['analysis_year', 'uf', 'SE', 'data_iniSE']]
        .rename(columns={'SE': 'infodengue_peak_se', 'data_iniSE': 'infodengue_peak_date'})
    )
    peak_compare = peak_official.merge(peak_info, on=['analysis_year', 'uf'], how='inner')
    peak_compare['peak_week_abs_diff'] = (peak_compare['official_peak_date'] - peak_compare['infodengue_peak_date']).abs().dt.days / 7.0
    peak_compare = peak_compare.merge(state_order, on='uf', how='left')
    return aligned, weekly_metrics, annual_compare.merge(peak_compare, on=['analysis_year', 'uf', 'state', 'macroregion'], how='left')


def run_phase_robustness(long_data: pd.DataFrame, state_order: pd.DataFrame, threshold: float, max_freq_error: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sensitivity_path = ROOT / 'reports' / 'sensitivity_grid_results.csv'
    sensitivity = pd.read_csv(sensitivity_path)
    robust = sensitivity[(sensitivity['mean_r2'] >= threshold) & (sensitivity['annual_freq_error'] <= max_freq_error)].copy()
    robust = robust.sort_values(['mean_r2', 'median_r2'], ascending=False).reset_index(drop=True)
    if robust.empty:
        raise RuntimeError('No robust phase configurations matched the requested thresholds.')

    phase_records = []
    phase_vectors = []
    for row in robust.itertuples(index=False):
        panel = build_panel(long_data, state_order, start_year=int(row.start_year), end_year=int(row.end_year), value_col='p_inc100k')
        observed = panel.to_numpy(dtype=float)
        transformed = apply_transform(observed, transform=str(row.transform))
        standardized, _, _ = standardize_rows(transformed)
        hankel = fit_hankel_dmd(standardized, rank=int(row.rank), delays=int(row.delay))
        frequencies = cycles_per_year(hankel.embedded)
        energies = mode_energy(hankel.embedded)
        annual_idx = choose_annual_mode(frequencies, energies, hankel.embedded.omega)
        phases = wrapped_weeks(np.angle(hankel.observation_modes[:, annual_idx]))
        phase_vectors.append(phases)
        config_label = f"{row.window} | {row.transform} | r{int(row.rank)} d{int(row.delay)}"
        for uf, phase_value in zip(panel.index, phases):
            phase_records.append(
                {
                    'config': config_label,
                    'window': row.window,
                    'transform': row.transform,
                    'rank': int(row.rank),
                    'delay': int(row.delay),
                    'uf': uf,
                    'phase_weeks': float(phase_value),
                }
            )

    phase_long = pd.DataFrame(phase_records).merge(state_order, on='uf', how='left')
    phase_summary = (
        phase_long.groupby(['uf', 'state', 'macroregion'], as_index=False)
        .agg(mean_phase_weeks=('phase_weeks', 'mean'), sd_phase_weeks=('phase_weeks', 'std'))
        .sort_values('mean_phase_weeks')
        .reset_index(drop=True)
    )

    phase_matrix = np.vstack(phase_vectors)
    rank_matrix = np.argsort(np.argsort(phase_matrix, axis=1), axis=1)
    pairwise = []
    for i in range(rank_matrix.shape[0]):
        for j in range(i + 1, rank_matrix.shape[0]):
            pairwise.append(float(np.corrcoef(rank_matrix[i], rank_matrix[j])[0, 1]))
    summary = {
        'n_robust_configs': int(len(robust)),
        'mean_pairwise_phase_rank_corr': float(np.mean(pairwise)),
        'median_pairwise_phase_rank_corr': float(np.median(pairwise)),
        'median_state_phase_sd_weeks': float(phase_summary['sd_phase_weeks'].median()),
    }
    return phase_long, phase_summary, summary


def compute_spod_outputs(
    panel: pd.DataFrame,
    state_order: pd.DataFrame,
    robust_phase_summary: pd.DataFrame,
    phase_onset: pd.DataFrame,
    dmd_rank: int,
    dmd_delay: int,
    segment_length: int,
    overlap: int,
    bootstrap_samples: int,
    target_frequency: float,
    transform: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    observed = panel.to_numpy(dtype=float)
    transformed = apply_transform(observed, transform=transform)
    standardized, _, _ = standardize_rows(transformed)

    full_window_hankel = fit_hankel_dmd(standardized, rank=dmd_rank, delays=dmd_delay)
    dmd_frequencies = cycles_per_year(full_window_hankel.embedded)
    dmd_energies = mode_energy(full_window_hankel.embedded)
    dmd_annual_idx = choose_annual_mode(dmd_frequencies, dmd_energies, full_window_hankel.embedded.omega)
    dmd_phase = pd.DataFrame(
        {
            'uf': panel.index,
            'dmd_full_phase_weeks': wrapped_weeks(np.angle(full_window_hankel.observation_modes[:, dmd_annual_idx])),
            'dmd_full_mode_magnitude': np.abs(full_window_hankel.observation_modes[:, dmd_annual_idx]),
        }
    )

    spod = fit_spod(standardized, segment_length=segment_length, overlap=overlap)
    spod_idx = nearest_spod_frequency_index(spod, target_frequency)
    spod_boot = bootstrap_spod_frequency_mode(
        spod,
        frequency_index=spod_idx,
        n_boot=bootstrap_samples,
        rng_seed=RNG_SEED,
        reference_index=0,
    )

    selected_mode = spod.modes[spod_idx, :, 0]
    state_summary = state_order.set_index('uf').loc[panel.index].reset_index()
    state_summary['spod_phase_weeks'] = spod_boot['phase_weeks']
    state_summary['spod_phase_ci_low'] = spod_boot['phase_ci_low']
    state_summary['spod_phase_ci_high'] = spod_boot['phase_ci_high']
    state_summary['spod_phase_sd_weeks'] = spod_boot['phase_sd_weeks']
    state_summary['spod_mode_magnitude'] = np.abs(selected_mode)
    state_summary['spod_ci_width_weeks'] = state_summary['spod_phase_ci_high'] - state_summary['spod_phase_ci_low']
    state_summary = state_summary.merge(dmd_phase, on='uf', how='left')
    if state_summary['spod_phase_weeks'].corr(state_summary['dmd_full_phase_weeks'], method='spearman') < 0:
        phase_ci_low = -state_summary['spod_phase_ci_high'].to_numpy()
        phase_ci_high = -state_summary['spod_phase_ci_low'].to_numpy()
        state_summary['spod_phase_weeks'] = -state_summary['spod_phase_weeks']
        state_summary['spod_phase_ci_low'] = phase_ci_low
        state_summary['spod_phase_ci_high'] = phase_ci_high
    state_summary = state_summary.merge(
        robust_phase_summary[['uf', 'mean_phase_weeks', 'sd_phase_weeks']].rename(
            columns={'mean_phase_weeks': 'dmd_robust_mean_phase_weeks', 'sd_phase_weeks': 'dmd_robust_sd_weeks'}
        ),
        on='uf',
        how='left',
    )
    state_summary = state_summary.merge(phase_onset[['uf', 'median_week_20pct']], on='uf', how='left')
    state_summary['spod_minus_dmd_full_weeks'] = wrapped_week_difference(
        state_summary['spod_phase_weeks'].to_numpy(),
        state_summary['dmd_full_phase_weeks'].to_numpy(),
    )
    state_summary['spod_minus_dmd_robust_weeks'] = wrapped_week_difference(
        state_summary['spod_phase_weeks'].to_numpy(),
        state_summary['dmd_robust_mean_phase_weeks'].to_numpy(),
    )
    state_summary['spod_dmd_full_outside_ci'] = (
        (state_summary['dmd_full_phase_weeks'] < state_summary['spod_phase_ci_low'])
        | (state_summary['dmd_full_phase_weeks'] > state_summary['spod_phase_ci_high'])
    )
    state_summary['spod_dmd_robust_outside_ci'] = (
        (state_summary['dmd_robust_mean_phase_weeks'] < state_summary['spod_phase_ci_low'])
        | (state_summary['dmd_robust_mean_phase_weeks'] > state_summary['spod_phase_ci_high'])
    )
    state_summary = state_summary.sort_values('spod_phase_weeks').reset_index(drop=True)

    annual_spectrum = pd.DataFrame(
        {
            'frequency_cpy': spod.frequencies_cpy,
            'leading_eigenvalue': spod.eigenvalues[:, 0],
            'leading_energy_fraction': spod.eigenvalues[:, 0] / np.maximum(spod.eigenvalues.sum(axis=1), 1e-12),
        }
    )
    annual_spectrum['is_selected_frequency'] = annual_spectrum.index == spod_idx

    rng = np.random.default_rng(RNG_SEED)
    spod_onset_est, spod_onset_low, spod_onset_high = bootstrap_xy_statistic(
        state_summary['spod_phase_weeks'].to_numpy(),
        state_summary['median_week_20pct'].to_numpy(),
        lambda x, y: pd.Series(x).corr(pd.Series(y), method='spearman'),
        bootstrap_samples,
        rng,
    )

    outside_full = state_summary.loc[state_summary['spod_dmd_full_outside_ci'], 'uf'].tolist()
    outside_robust = state_summary.loc[state_summary['spod_dmd_robust_outside_ci'], 'uf'].tolist()
    comparison_summary = pd.DataFrame(
        [
            {
                'metric': 'spod_selected_frequency_cpy',
                'estimate': float(annual_spectrum.loc[annual_spectrum['is_selected_frequency'], 'frequency_cpy'].iloc[0]),
                'ci_low': np.nan,
                'ci_high': np.nan,
                'units': 'cycles/year',
                'note': 'Nearest Welch frequency bin to the annual target.',
            },
            {
                'metric': 'spod_segment_length_weeks',
                'estimate': float(segment_length),
                'ci_low': np.nan,
                'ci_high': np.nan,
                'units': 'weeks',
                'note': 'Welch segment length used for SPOD.',
            },
            {
                'metric': 'spod_n_segments',
                'estimate': float(spod_boot['n_segments']),
                'ci_low': np.nan,
                'ci_high': np.nan,
                'units': 'segments',
                'note': 'Number of overlapping Welch segments.',
            },
            {
                'metric': 'spod_leading_annual_energy_fraction',
                'estimate': float(spod_boot['leading_energy_fraction']),
                'ci_low': float(spod_boot['leading_energy_fraction_ci_low']),
                'ci_high': float(spod_boot['leading_energy_fraction_ci_high']),
                'units': 'fraction',
                'note': 'Share of annual-bin cross-spectral energy in the leading SPOD mode.',
            },
            {
                'metric': 'spod_vs_full_window_hankel_spearman',
                'estimate': float(state_summary['spod_phase_weeks'].corr(state_summary['dmd_full_phase_weeks'], method='spearman')),
                'ci_low': np.nan,
                'ci_high': np.nan,
                'units': 'correlation',
                'note': 'Rank agreement between SPOD and the full-window Hankel DMD phase ordering.',
            },
            {
                'metric': 'spod_vs_robust_hankel_spearman',
                'estimate': float(state_summary['spod_phase_weeks'].corr(state_summary['dmd_robust_mean_phase_weeks'], method='spearman')),
                'ci_low': np.nan,
                'ci_high': np.nan,
                'units': 'correlation',
                'note': 'Rank agreement between SPOD and the robustness-pooled DMD phase estimate.',
            },
            {
                'metric': 'spod_vs_official_week20_spearman',
                'estimate': float(spod_onset_est),
                'ci_low': float(spod_onset_low),
                'ci_high': float(spod_onset_high),
                'units': 'correlation',
                'note': 'Association between SPOD annual phase and official early-season burden timing.',
            },
            {
                'metric': 'median_abs_spod_minus_full_window_hankel_weeks',
                'estimate': float(np.median(np.abs(state_summary['spod_minus_dmd_full_weeks']))),
                'ci_low': np.nan,
                'ci_high': np.nan,
                'units': 'weeks',
                'note': 'Median absolute circular phase difference between SPOD and full-window Hankel DMD.',
            },
            {
                'metric': 'median_spod_phase_ci_width_weeks',
                'estimate': float(np.median(state_summary['spod_ci_width_weeks'])),
                'ci_low': np.nan,
                'ci_high': np.nan,
                'units': 'weeks',
                'note': 'Median width of the state-level 95% SPOD phase interval.',
            },
            {
                'metric': 'states_outside_spod_ci_full_window_hankel',
                'estimate': float(len(outside_full)),
                'ci_low': np.nan,
                'ci_high': np.nan,
                'units': 'states',
                'note': ', '.join(outside_full) if outside_full else 'None',
            },
            {
                'metric': 'states_outside_spod_ci_robust_hankel',
                'estimate': float(len(outside_robust)),
                'ci_low': np.nan,
                'ci_high': np.nan,
                'units': 'states',
                'note': ', '.join(outside_robust) if outside_robust else 'None',
            },
        ]
    )
    return annual_spectrum, state_summary, comparison_summary


def compute_onset_timing_outputs(
    official_weekly: pd.DataFrame,
    phase_summary: pd.DataFrame,
    threshold_primary: float,
    threshold_secondary: float,
    bootstrap_samples: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    threshold_specs = [
        (threshold_primary, f'week_{int(round(threshold_primary * 100)):02d}pct'),
        (threshold_secondary, f'week_{int(round(threshold_secondary * 100)):02d}pct'),
    ]
    yearly_rows = []
    for (analysis_year, uf), subset in official_weekly.groupby(['analysis_year', 'uf']):
        subset = subset.sort_values('SE').reset_index(drop=True)
        total = float(subset['official_cases'].sum())
        if total <= 0.0:
            continue
        cumulative = subset['official_cases'].cumsum() / total
        row = {
            'analysis_year': int(analysis_year),
            'uf': uf,
            'state': subset.iloc[0]['state'],
            'macroregion': subset.iloc[0]['macroregion'],
        }
        for threshold, column in threshold_specs:
            idx = int(np.argmax(cumulative.to_numpy() >= threshold))
            row[column] = int(subset.iloc[idx]['SE'] % 100)
        yearly_rows.append(row)

    onset_yearly = pd.DataFrame(yearly_rows).sort_values(['analysis_year', 'uf']).reset_index(drop=True)
    state_onset = (
        onset_yearly.groupby(['uf', 'state', 'macroregion'], as_index=False)
        .agg(
            median_week_20pct=(f'week_{int(round(threshold_primary * 100)):02d}pct', 'median'),
            median_week_25pct=(f'week_{int(round(threshold_secondary * 100)):02d}pct', 'median'),
            mean_week_20pct=(f'week_{int(round(threshold_primary * 100)):02d}pct', 'mean'),
        )
    )
    phase_onset = phase_summary.merge(state_onset, on=['uf', 'state', 'macroregion'], how='left')
    phase_onset = phase_onset.sort_values('mean_phase_weeks', ascending=False).reset_index(drop=True)

    rng = np.random.default_rng(RNG_SEED)
    spearman_est, spearman_low, spearman_high = bootstrap_xy_statistic(
        phase_onset['mean_phase_weeks'].to_numpy(),
        phase_onset['median_week_20pct'].to_numpy(),
        lambda x, y: pd.Series(x).corr(pd.Series(y), method='spearman'),
        bootstrap_samples,
        rng,
    )
    pearson_est, pearson_low, pearson_high = bootstrap_xy_statistic(
        phase_onset['mean_phase_weeks'].to_numpy(),
        phase_onset['median_week_20pct'].to_numpy(),
        lambda x, y: np.corrcoef(x, y)[0, 1],
        bootstrap_samples,
        rng,
    )
    association_summary = pd.DataFrame(
        [
            {
                'metric': 'spearman_phase_vs_median_week_20pct',
                'estimate': spearman_est,
                'ci_low': spearman_low,
                'ci_high': spearman_high,
            },
            {
                'metric': 'pearson_phase_vs_median_week_20pct',
                'estimate': pearson_est,
                'ci_low': pearson_low,
                'ci_high': pearson_high,
            },
        ]
    )

    group_size = max(1, len(phase_onset) // 4)
    phase_onset['phase_group'] = 'Middle'
    phase_onset.loc[phase_onset.index[:group_size], 'phase_group'] = 'Leading DMD-phase quartile'
    phase_onset.loc[phase_onset.index[-group_size:], 'phase_group'] = 'Lagging DMD-phase quartile'

    onset_with_groups = onset_yearly.merge(phase_onset[['uf', 'phase_group']], on='uf', how='left')
    yearly_group = (
        onset_with_groups[onset_with_groups['phase_group'] != 'Middle']
        .groupby(['analysis_year', 'phase_group'], as_index=False)
        .agg(median_week_20pct=(f'week_{int(round(threshold_primary * 100)):02d}pct', 'median'))
    )
    yearly_wide = yearly_group.pivot(index='analysis_year', columns='phase_group', values='median_week_20pct').reset_index()
    yearly_wide['lag_minus_lead_weeks'] = yearly_wide['Lagging DMD-phase quartile'] - yearly_wide['Leading DMD-phase quartile']

    lag_lead_diff = yearly_wide['lag_minus_lead_weeks'].to_numpy(dtype=float)
    lag_lead_estimate = float(np.median(lag_lead_diff))
    lag_lead_boot = np.zeros(bootstrap_samples, dtype=float)
    for idx in range(bootstrap_samples):
        sample = lag_lead_diff[rng.integers(0, lag_lead_diff.size, lag_lead_diff.size)]
        lag_lead_boot[idx] = float(np.median(sample))
    lag_lead_low = float(np.quantile(lag_lead_boot, 0.025))
    lag_lead_high = float(np.quantile(lag_lead_boot, 0.975))

    macroregion_summary = (
        phase_onset.groupby('macroregion', as_index=False)
        .agg(
            mean_phase_weeks=('mean_phase_weeks', 'mean'),
            mean_week_20pct=('median_week_20pct', 'mean'),
            median_week_20pct=('median_week_20pct', 'median'),
        )
        .sort_values('mean_week_20pct')
        .reset_index(drop=True)
    )
    reference_region = str(macroregion_summary.iloc[0]['macroregion'])
    reference_values = phase_onset.loc[phase_onset['macroregion'] == reference_region, 'median_week_20pct'].to_numpy(dtype=float)
    contrast_rows = []
    for region in macroregion_summary['macroregion']:
        compare_values = phase_onset.loc[phase_onset['macroregion'] == region, 'median_week_20pct'].to_numpy(dtype=float)
        if region == reference_region:
            contrast_rows.append(
                {
                    'reference_region': reference_region,
                    'compare_region': region,
                    'mean_difference_weeks': 0.0,
                    'ci_low': 0.0,
                    'ci_high': 0.0,
                }
            )
            continue
        draws = np.zeros(bootstrap_samples, dtype=float)
        for idx in range(bootstrap_samples):
            ref_sample = reference_values[rng.integers(0, reference_values.size, reference_values.size)]
            cmp_sample = compare_values[rng.integers(0, compare_values.size, compare_values.size)]
            draws[idx] = float(np.mean(cmp_sample) - np.mean(ref_sample))
        contrast_rows.append(
            {
                'reference_region': reference_region,
                'compare_region': region,
                'mean_difference_weeks': float(np.mean(compare_values) - np.mean(reference_values)),
                'ci_low': float(np.quantile(draws, 0.025)),
                'ci_high': float(np.quantile(draws, 0.975)),
            }
        )
    macroregion_contrasts = pd.DataFrame(contrast_rows)

    operational_summary = {
        'lead_group_states': ', '.join(phase_onset.loc[phase_onset['phase_group'] == 'Leading DMD-phase quartile', 'uf']),
        'lag_group_states': ', '.join(phase_onset.loc[phase_onset['phase_group'] == 'Lagging DMD-phase quartile', 'uf']),
        'median_lag_minus_lead_week_20pct': lag_lead_estimate,
        'ci_low': lag_lead_low,
        'ci_high': lag_lead_high,
        'reference_region': reference_region,
    }

    return onset_yearly, phase_onset, association_summary, yearly_wide, macroregion_summary, macroregion_contrasts, operational_summary


def summarize_uncertainty(
    official_weekly_metrics: pd.DataFrame,
    annual_compare: pd.DataFrame,
    phase_long: pd.DataFrame,
    phase_summary_stats: dict,
    association_summary: pd.DataFrame,
    operational_summary: dict,
    bootstrap_samples: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    rows = []

    weekly_est, weekly_low, weekly_high = bootstrap_statistic(
        official_weekly_metrics['weekly_case_corr'].to_numpy(),
        np.mean,
        bootstrap_samples,
        rng,
    )
    rows.append({'metric': 'mean_weekly_state_correlation', 'estimate': weekly_est, 'ci_low': weekly_low, 'ci_high': weekly_high, 'units': 'correlation'})

    annual_est, annual_low, annual_high = bootstrap_xy_statistic(
        annual_compare['official_cases_annual'].to_numpy(),
        annual_compare['infodengue_cases_annual'].to_numpy(),
        lambda x, y: np.corrcoef(x, y)[0, 1],
        bootstrap_samples,
        rng,
    )
    rows.append({'metric': 'annual_state_year_correlation', 'estimate': annual_est, 'ci_low': annual_low, 'ci_high': annual_high, 'units': 'correlation'})

    peak_est, peak_low, peak_high = bootstrap_statistic(
        annual_compare['peak_week_abs_diff'].to_numpy(),
        np.median,
        bootstrap_samples,
        rng,
    )
    rows.append({'metric': 'median_peak_timing_absolute_difference', 'estimate': peak_est, 'ci_low': peak_low, 'ci_high': peak_high, 'units': 'weeks'})

    phase_matrix = phase_long.pivot(index='config', columns='uf', values='phase_weeks').sort_index(axis=1).to_numpy(dtype=float)
    pairwise_draws = np.zeros(bootstrap_samples, dtype=float)
    state_sd_draws = np.zeros(bootstrap_samples, dtype=float)
    for idx in range(bootstrap_samples):
        sample_idx = rng.integers(0, phase_matrix.shape[0], phase_matrix.shape[0])
        sample = phase_matrix[sample_idx]
        ranks = np.argsort(np.argsort(sample, axis=1), axis=1)
        pairwise = []
        for left in range(ranks.shape[0]):
            for right in range(left + 1, ranks.shape[0]):
                pairwise.append(float(np.corrcoef(ranks[left], ranks[right])[0, 1]))
        pairwise_draws[idx] = float(np.mean(pairwise))
        state_sd_draws[idx] = float(np.nanmedian(sample.std(axis=0, ddof=1)))
    rows.append({'metric': 'mean_pairwise_phase_rank_correlation', 'estimate': float(phase_summary_stats['mean_pairwise_phase_rank_corr']), 'ci_low': float(np.quantile(pairwise_draws, 0.025)), 'ci_high': float(np.quantile(pairwise_draws, 0.975)), 'units': 'correlation'})
    rows.append({'metric': 'median_state_phase_sd', 'estimate': float(phase_summary_stats['median_state_phase_sd_weeks']), 'ci_low': float(np.quantile(state_sd_draws, 0.025)), 'ci_high': float(np.quantile(state_sd_draws, 0.975)), 'units': 'weeks'})

    assoc_row = association_summary.loc[association_summary['metric'] == 'spearman_phase_vs_median_week_20pct'].iloc[0]
    rows.append({'metric': 'spearman_phase_vs_official_week20', 'estimate': float(assoc_row['estimate']), 'ci_low': float(assoc_row['ci_low']), 'ci_high': float(assoc_row['ci_high']), 'units': 'correlation'})
    rows.append({'metric': 'median_lead_vs_lag_week20_difference', 'estimate': float(operational_summary['median_lag_minus_lead_week_20pct']), 'ci_low': float(operational_summary['ci_low']), 'ci_high': float(operational_summary['ci_high']), 'units': 'weeks'})
    return pd.DataFrame(rows)


def _iter_exterior_rings(geometry: dict) -> list[np.ndarray]:
    if geometry['type'] == 'Polygon':
        polygons = [geometry['coordinates']]
    elif geometry['type'] == 'MultiPolygon':
        polygons = geometry['coordinates']
    else:
        raise ValueError(f"Unsupported geometry type: {geometry['type']}")
    rings = []
    for polygon in polygons:
        if polygon and polygon[0]:
            rings.append(np.asarray(polygon[0], dtype=float))
    return rings


def _largest_ring(rings: list[np.ndarray]) -> np.ndarray:
    return max(rings, key=lambda ring: abs(np.ptp(ring[:, 0]) * np.ptp(ring[:, 1])))


def _plot_state_choropleth(ax, geojson: dict, state_code_to_uf: dict[str, str], value_map: dict[str, float], cmap_name: str, colorbar_label: str) -> None:
    valid_values = np.asarray([value for value in value_map.values() if np.isfinite(value)], dtype=float)
    norm = Normalize(vmin=float(valid_values.min()), vmax=float(valid_values.max()))
    cmap = plt.get_cmap(cmap_name)
    for feature in geojson['features']:
        state_code = str(feature.get('properties', {}).get('codarea', '')).zfill(2)
        uf = state_code_to_uf.get(state_code)
        if uf is None:
            continue
        value = value_map.get(uf, np.nan)
        color = cmap(norm(value)) if np.isfinite(value) else '#d9d9d9'
        rings = _iter_exterior_rings(feature['geometry'])
        for ring in rings:
            ax.fill(ring[:, 0], ring[:, 1], facecolor=color, edgecolor='white', linewidth=0.55)
        centroid_ring = _largest_ring(rings)
        dx, dy = STATE_LABEL_OFFSETS.get(uf, (0.0, 0.0))
        ax.text(centroid_ring[:, 0].mean() + dx, centroid_ring[:, 1].mean() + dy, uf, ha='center', va='center', fontsize=8.5, color='0.15')
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    colorbar = plt.colorbar(sm, ax=ax, shrink=0.78)
    colorbar.set_label(colorbar_label, fontsize=13)
    colorbar.ax.tick_params(labelsize=11)
    ax.set_aspect('equal')
    ax.axis('off')


def plot_phase_spatial_maps(phase_summary: pd.DataFrame, geojson: dict, state_code_to_uf: dict[str, str], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 8))
    _plot_state_choropleth(axes[0], geojson, state_code_to_uf, phase_summary.set_index('uf')['mean_phase_weeks'].to_dict(), 'coolwarm', 'Wrapped phase (weeks; AC reference)')
    _plot_state_choropleth(axes[1], geojson, state_code_to_uf, phase_summary.set_index('uf')['sd_phase_weeks'].fillna(0.0).to_dict(), 'YlOrBr', 'Phase SD across robust configs (weeks)')
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)



def _plot_moran_panel(
    ax,
    scatter: pd.DataFrame,
    value_col: str,
    lag_col: str,
    title: str,
    summary_row: pd.Series,
    annotate_points: bool = False,
    legend: bool = False,
) -> None:
    ax.axhline(0.0, color='0.7', linewidth=0.9)
    ax.axvline(0.0, color='0.7', linewidth=0.9)
    x_values = scatter[value_col].to_numpy(dtype=float)
    y_values = scatter[lag_col].to_numpy(dtype=float)
    grid = np.linspace(float(x_values.min()) - 0.15, float(x_values.max()) + 0.15, 100)
    ax.plot(grid, float(summary_row['estimate']) * grid, color='0.25', linestyle='--', linewidth=1.2)
    for region, subset in scatter.groupby('macroregion'):
        ax.scatter(subset[value_col], subset[lag_col], color=MACROREGION_COLORS[region], s=54, alpha=0.88, label=region if legend else None)
    if annotate_points:
        for row in scatter.itertuples(index=False):
            ax.text(getattr(row, value_col) + 0.03, getattr(row, lag_col) + 0.03, row.uf, fontsize=8.5, color='0.15')
    ax.set_title(title, fontsize=15)
    ax.set_xlabel('Standardized observed value')
    ax.set_ylabel('Spatial lag of standardized value')
    ax.text(
        0.03,
        0.97,
        f"Moran's I = {float(summary_row['estimate']):.3f}\nPermutation p {format_permutation_p_value(float(summary_row['p_permutation']))}",
        transform=ax.transAxes,
        va='top',
        ha='left',
        fontsize=12,
        bbox={'boxstyle': 'round,pad=0.25', 'facecolor': 'white', 'edgecolor': '0.75', 'alpha': 0.92},
    )
    if legend:
        ax.legend(frameon=False, ncol=2, fontsize=11, loc='lower right')


def _plot_distance_decay_panel(
    ax,
    pairwise: pd.DataFrame,
    value_col: str,
    title: str,
    y_label: str,
    summary_row: pd.Series,
    line_color: str,
) -> None:
    ax.scatter(pairwise['distance_km'], pairwise[value_col], color='0.55', alpha=0.28, s=22)
    coefficients = np.polyfit(pairwise['distance_km'], pairwise[value_col], 1)
    grid = np.linspace(0.0, float(pairwise['distance_km'].max()), 100)
    ax.plot(grid, coefficients[0] * grid + coefficients[1], color='0.35', linestyle='--', linewidth=1.1)
    bin_edges = np.unique(np.quantile(pairwise['distance_km'], np.linspace(0.0, 1.0, 7)))
    if bin_edges.size >= 3:
        binned = pairwise.copy()
        binned['distance_bin'] = pd.cut(binned['distance_km'], bins=bin_edges, include_lowest=True, duplicates='drop')
        trend = (
            binned.groupby('distance_bin', as_index=False, observed=False)
            .agg(mean_distance=('distance_km', 'mean'), median_value=(value_col, 'median'))
            .dropna()
        )
        ax.plot(trend['mean_distance'], trend['median_value'], color=line_color, linewidth=2.2, marker='o', markersize=5.0)
    ax.set_title(title, fontsize=15)
    ax.set_xlabel('Centroid distance (km)')
    ax.set_ylabel(y_label)
    ax.text(
        0.03,
        0.97,
        f"Matrix r = {float(summary_row['estimate']):.3f}\nPermutation p {format_permutation_p_value(float(summary_row['p_permutation']))}",
        transform=ax.transAxes,
        va='top',
        ha='left',
        fontsize=12,
        bbox={'boxstyle': 'round,pad=0.25', 'facecolor': 'white', 'edgecolor': '0.75', 'alpha': 0.92},
    )


def plot_spatial_inference(summary: pd.DataFrame, pairwise: pd.DataFrame, scatter: pd.DataFrame, output_path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(14, 11))
    phase_moran_row = summary.loc[summary['metric'] == 'phase_global_moran_i'].iloc[0]
    phase_decay_row = summary.loc[summary['metric'] == 'phase_distance_decay_correlation'].iloc[0]
    onset_moran_row = summary.loc[summary['metric'] == 'official_onset_global_moran_i'].iloc[0]
    onset_decay_row = summary.loc[summary['metric'] == 'official_onset_distance_decay_correlation'].iloc[0]

    _plot_moran_panel(
        axes[0, 0],
        scatter,
        value_col='phase_z',
        lag_col='phase_spatial_lag_z',
        title='DMD phase Moran scatter',
        summary_row=phase_moran_row,
        annotate_points=True,
        legend=True,
    )
    _plot_distance_decay_panel(
        axes[0, 1],
        pairwise,
        value_col='abs_phase_diff_weeks',
        title='DMD phase distance decay',
        y_label='Absolute wrapped phase difference (weeks)',
        summary_row=phase_decay_row,
        line_color='#2c7fb8',
    )
    _plot_moran_panel(
        axes[1, 0],
        scatter,
        value_col='onset_z',
        lag_col='onset_spatial_lag_z',
        title='Official onset Moran scatter',
        summary_row=onset_moran_row,
    )
    _plot_distance_decay_panel(
        axes[1, 1],
        pairwise,
        value_col='abs_onset_diff_weeks',
        title='Official onset distance decay',
        y_label='Absolute difference in median onset week',
        summary_row=onset_decay_row,
        line_color='#f16913',
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(figure)


def plot_spod_phase_comparison(annual_spectrum: pd.DataFrame, state_summary: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 9), gridspec_kw={'width_ratios': [1.0, 1.35]})

    spectrum = annual_spectrum[annual_spectrum['frequency_cpy'] <= 4.0].copy()
    axes[0].plot(spectrum['frequency_cpy'], spectrum['leading_energy_fraction'], color='#4c78a8', linewidth=2.0)
    axes[0].scatter(
        spectrum.loc[spectrum['is_selected_frequency'], 'frequency_cpy'],
        spectrum.loc[spectrum['is_selected_frequency'], 'leading_energy_fraction'],
        color='#f58518',
        s=80,
        zorder=3,
    )
    axes[0].axvline(1.0, color='0.35', linestyle='--', linewidth=1.0)
    axes[0].set_xlabel('Frequency (cycles/year)')
    axes[0].set_ylabel('Leading SPOD energy fraction')
    axes[0].grid(alpha=0.2)

    ordered = state_summary.sort_values('spod_phase_weeks').reset_index(drop=True)
    y_pos = np.arange(len(ordered), dtype=float)
    xerr = np.vstack([
        ordered['spod_phase_weeks'] - ordered['spod_phase_ci_low'],
        ordered['spod_phase_ci_high'] - ordered['spod_phase_weeks'],
    ])
    axes[1].errorbar(
        ordered['spod_phase_weeks'],
        y_pos,
        xerr=xerr,
        fmt='none',
        ecolor='0.6',
        elinewidth=1.0,
        capsize=3,
        zorder=1,
    )
    for region, subset in ordered.groupby('macroregion'):
        axes[1].scatter(subset['spod_phase_weeks'], subset.index, color=MACROREGION_COLORS[region], s=48, zorder=3)
    axes[1].scatter(ordered['dmd_full_phase_weeks'], y_pos, marker='x', color='0.15', s=44, linewidths=1.2, zorder=4)
    axes[1].axvline(0.0, color='0.35', linewidth=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(ordered['uf'])
    axes[1].set_xlabel('Wrapped phase (weeks; AC reference)')

    legend_handles = [
        Line2D([0], [0], marker='o', linestyle='', color=MACROREGION_COLORS[region], markersize=8, label=region)
        for region in MACROREGION_COLORS
    ]
    legend_handles.append(Line2D([0], [0], marker='x', linestyle='', color='0.15', markersize=8, label='Full-window Hankel DMD'))
    axes[1].legend(handles=legend_handles, frameon=False, loc='lower right')

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_phase_onset_association(phase_onset: pd.DataFrame, association_summary: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    for region, subset in phase_onset.groupby('macroregion'):
        ax.scatter(subset['mean_phase_weeks'], subset['median_week_20pct'], color=MACROREGION_COLORS[region], s=62, alpha=0.88, label=region)
        for row in subset.itertuples(index=False):
            ax.text(row.mean_phase_weeks + 0.15, row.median_week_20pct + 0.1, row.uf, fontsize=9)
    coefficients = np.polyfit(phase_onset['mean_phase_weeks'], phase_onset['median_week_20pct'], 1)
    x_values = np.linspace(float(phase_onset['mean_phase_weeks'].min()), float(phase_onset['mean_phase_weeks'].max()), 100)
    ax.plot(x_values, coefficients[0] * x_values + coefficients[1], color='0.3', linestyle='--', linewidth=1.2)
    summary_row = association_summary.loc[association_summary['metric'] == 'spearman_phase_vs_median_week_20pct'].iloc[0]
    ax.text(0.03, 0.97, rf"Spearman $\rho$ = {summary_row['estimate']:.3f} [{summary_row['ci_low']:.3f}, {summary_row['ci_high']:.3f}]", transform=ax.transAxes, va='top', ha='left', fontsize=13, bbox={'boxstyle': 'round,pad=0.25', 'facecolor': 'white', 'edgecolor': '0.7', 'alpha': 0.9})
    ax.set_xlabel('Mean wrapped DMD phase (weeks; AC reference)')
    ax.set_ylabel('Median official week reaching 20% of annual burden')
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_operational_window_by_year(yearly_wide: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(yearly_wide['analysis_year'], yearly_wide['Leading DMD-phase quartile'], marker='o', linewidth=2.2, label='Leading DMD-phase quartile', color='#2c7fb8')
    ax.plot(yearly_wide['analysis_year'], yearly_wide['Lagging DMD-phase quartile'], marker='o', linewidth=2.2, label='Lagging DMD-phase quartile', color='#f16913')
    for row in yearly_wide.itertuples(index=False):
        ax.plot([row.analysis_year, row.analysis_year], [row[1], row[2]], color='0.75', linewidth=1.0)
    ax.set_xlabel('Year')
    ax.set_ylabel('Median official week reaching 20% of annual burden')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_method_comparison(summary: pd.DataFrame, output_path: Path) -> None:
    ordered = summary.sort_values('mean_r2')
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].barh(ordered['method'], ordered['mean_r2'], color='#4c78a8')
    axes[0].axvline(0.0, color='0.2', linewidth=1)
    axes[0].set_xlabel(r'Rolling Mean $R^2$')
    axes[1].barh(ordered['method'], ordered['mean_corr'], color='#f58518')
    axes[1].axvline(0.0, color='0.2', linewidth=1)
    axes[1].set_xlabel('Rolling Mean Correlation')
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_official_state_correlations(weekly_metrics: pd.DataFrame, output_path: Path) -> None:
    ordered = weekly_metrics.sort_values('weekly_case_corr').reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 7))
    colors = [MACROREGION_COLORS[region] for region in ordered['macroregion']]
    ax.bar(ordered['uf'], ordered['weekly_case_corr'], color=colors)
    ax.axhline(0.0, color='0.2', linewidth=1)
    ax.set_ylabel('Weekly case correlation')
    ax.tick_params(axis='x', rotation=45)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_official_annual_scatter(annual_compare: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = annual_compare['macroregion'].map(MACROREGION_COLORS)
    ax.scatter(annual_compare['official_cases_annual'], annual_compare['infodengue_cases_annual'], c=colors, alpha=0.75, s=40)
    max_value = float(max(annual_compare['official_cases_annual'].max(), annual_compare['infodengue_cases_annual'].max()))
    ax.plot([0.0, max_value], [0.0, max_value], linestyle='--', color='0.4')
    ax.set_xlabel('Official annual probable cases')
    ax.set_ylabel('InfoDengue annual estimated cases')
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_standardized_overlay(aligned: pd.DataFrame, output_path: Path, selected_ufs: list[str]) -> None:
    fig, axes = plt.subplots(len(selected_ufs), 1, figsize=(13, 10), sharex=True)
    if len(selected_ufs) == 1:
        axes = [axes]
    for ax, uf in zip(axes, selected_ufs):
        subset = aligned[aligned['uf'] == uf].sort_values('SE')
        x = subset['data_iniSE']
        official = (subset['official_cases'] - subset['official_cases'].mean()) / subset['official_cases'].std(ddof=0)
        info = (subset['infodengue_cases'] - subset['infodengue_cases'].mean()) / subset['infodengue_cases'].std(ddof=0)
        ax.plot(x, official, color='#4c78a8', linewidth=1.1, label='Official frozen series')
        ax.plot(x, info, color='#f58518', linewidth=1.1, label='InfoDengue aggregate')
        ax.set_title(uf, fontsize=14)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_phase_robustness(phase_summary: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    ordered = phase_summary.sort_values('mean_phase_weeks').reset_index(drop=True)
    colors = [MACROREGION_COLORS[region] for region in ordered['macroregion']]
    ax.errorbar(
        ordered['uf'],
        ordered['mean_phase_weeks'],
        yerr=ordered['sd_phase_weeks'].fillna(0.0),
        fmt='none',
        ecolor='0.35',
        elinewidth=1,
        capsize=3,
    )
    ax.scatter(ordered['uf'], ordered['mean_phase_weeks'], c=colors, s=55)
    ax.axhline(0.0, color='0.2', linewidth=1)
    ax.set_ylabel('Annual-mode phase (weeks)')
    ax.tick_params(axis='x', rotation=45)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def select_example_ufs(state_metrics: pd.DataFrame) -> list[str]:
    preferred = [uf for uf in ['AM', 'CE', 'RJ', 'SP'] if uf in set(state_metrics['uf'])]
    if preferred:
        return preferred
    return state_metrics.sort_values('weekly_case_corr', ascending=False)['uf'].head(4).tolist()


def main() -> None:
    args = parse_args()
    ensure_dirs()

    long_data = pd.read_csv(args.data_path, parse_dates=['data_iniSE'])
    state_order = long_data[['uf', 'state', 'macroregion']].drop_duplicates('uf').sort_values('uf').reset_index(drop=True)
    municipalities = load_or_fetch_municipalities(ROOT / 'data' / 'geo' / 'ibge_municipalities.csv')
    week_lookup = long_data[['SE', 'data_iniSE']].drop_duplicates('SE').sort_values('SE').reset_index(drop=True)
    populations = long_data.sort_values('data_iniSE').drop_duplicates('uf', keep='last').set_index('uf')['pop_state']
    state_code_to_uf = build_state_code_map(municipalities)

    incidence_panel = build_panel(long_data, state_order, start_year=args.start_year, end_year=args.end_year, value_col='p_inc100k')
    rolling_summary, rolling_state_metrics, _, _ = run_rolling_evaluation(
        panel=incidence_panel,
        state_order=state_order,
        eval_start_year=args.eval_start_year,
        exact_rank=args.exact_rank,
        hankel_rank_current=args.hankel_rank_current,
        hankel_delay_current=args.hankel_delay_current,
        hankel_rank_seasonal=args.hankel_rank_seasonal,
        hankel_delay_seasonal=args.hankel_delay_seasonal,
    )
    rolling_summary.to_csv(ROOT / 'reports' / 'rolling_forecast_metrics.csv', index=False)
    rolling_state_metrics.to_csv(ROOT / 'reports' / 'rolling_forecast_state_metrics.csv', index=False)
    plot_method_comparison(rolling_summary, FIGURE_DIR / 'rolling_forecast_comparison.png')

    years = list(range(args.start_year, args.end_year + 1))
    official_weekly, official_annual, official_diagnostics = load_or_build_official_validation(
        years=years,
        municipalities=municipalities,
        state_order=state_order,
        week_lookup=week_lookup,
        populations=populations,
        refresh=args.refresh_official,
    )
    aligned, official_weekly_metrics, annual_compare = compare_with_infodengue(
        long_data=long_data,
        official_weekly=official_weekly,
        official_annual=official_annual,
        state_order=state_order,
    )
    official_weekly_metrics.to_csv(ROOT / 'reports' / 'official_validation_weekly_metrics.csv', index=False)
    annual_compare.to_csv(ROOT / 'reports' / 'official_validation_annual_compare.csv', index=False)
    official_diagnostics.to_csv(ROOT / 'reports' / 'official_validation_diagnostics.csv', index=False)
    plot_official_state_correlations(official_weekly_metrics, FIGURE_DIR / 'official_validation_weekly_state_corr.png')
    plot_official_annual_scatter(annual_compare, FIGURE_DIR / 'official_validation_annual_scatter.png')
    plot_standardized_overlay(aligned, FIGURE_DIR / 'official_validation_examples.png', select_example_ufs(official_weekly_metrics))

    phase_long, phase_summary, phase_summary_stats = run_phase_robustness(
        long_data=long_data,
        state_order=state_order,
        threshold=args.phase_threshold,
        max_freq_error=args.phase_max_freq_error,
    )
    phase_long.to_csv(ROOT / 'reports' / 'phase_robustness_long.csv', index=False)
    phase_summary.to_csv(ROOT / 'reports' / 'phase_robustness_summary.csv', index=False)
    plot_phase_robustness(phase_summary, FIGURE_DIR / 'phase_robustness.png')

    geojson = load_or_fetch_state_geojson(STATE_GEOJSON_CACHE, refresh=args.refresh_geojson)
    plot_phase_spatial_maps(phase_summary, geojson, state_code_to_uf, FIGURE_DIR / 'phase_spatial_map.png')
    state_centroids = compute_state_centroids(geojson, state_code_to_uf)

    onset_yearly, phase_onset, association_summary, yearly_wide, macroregion_summary, macroregion_contrasts, operational_summary = compute_onset_timing_outputs(
        official_weekly=official_weekly,
        phase_summary=phase_summary,
        threshold_primary=args.onset_threshold_primary,
        threshold_secondary=args.onset_threshold_secondary,
        bootstrap_samples=args.bootstrap_samples,
    )
    onset_yearly.to_csv(ROOT / 'reports' / 'official_onset_yearly.csv', index=False)
    phase_onset.to_csv(ROOT / 'reports' / 'official_onset_state_summary.csv', index=False)
    association_summary.to_csv(ROOT / 'reports' / 'phase_onset_association_summary.csv', index=False)
    yearly_wide.to_csv(ROOT / 'reports' / 'operational_window_by_year.csv', index=False)
    macroregion_summary.to_csv(ROOT / 'reports' / 'macroregion_onset_summary.csv', index=False)
    macroregion_contrasts.to_csv(ROOT / 'reports' / 'macroregion_onset_contrasts.csv', index=False)
    pd.DataFrame([operational_summary]).to_csv(ROOT / 'reports' / 'operational_timing_summary.csv', index=False)
    plot_phase_onset_association(phase_onset, association_summary, FIGURE_DIR / 'phase_onset_association.png')
    plot_operational_window_by_year(yearly_wide, FIGURE_DIR / 'operational_window_by_year.png')

    spatial_summary, spatial_pairwise, spatial_scatter = compute_spatial_inference_outputs(
        phase_summary=phase_summary,
        phase_onset=phase_onset,
        state_centroids=state_centroids,
        permutations=args.spatial_permutations,
    )
    spatial_summary.to_csv(ROOT / 'reports' / 'spatial_inference_summary.csv', index=False)
    spatial_pairwise.to_csv(ROOT / 'reports' / 'spatial_distance_decay_pairs.csv', index=False)
    spatial_scatter.to_csv(ROOT / 'reports' / 'spatial_moran_scatter.csv', index=False)
    plot_spatial_inference(spatial_summary, spatial_pairwise, spatial_scatter, FIGURE_DIR / 'spatial_dependence.png')

    climate_daily = load_or_fetch_state_daily_climate(
        state_centroids=state_centroids,
        start_year=args.start_year,
        end_year=args.end_year,
        refresh=args.refresh_climate,
    )
    climate_summary = summarize_state_year_climate(climate_daily, preseason_weeks=args.preseason_weeks)
    serotype_summary = load_or_build_serotype_state_year(
        years=years,
        municipalities=municipalities,
        refresh=args.refresh_serotype,
    )
    phase_control_frame, phase_control_summary = run_phase_climate_serotype_controls(
        onset_yearly=onset_yearly,
        phase_summary=phase_summary,
        climate_summary=climate_summary,
        serotype_summary=serotype_summary,
        state_order=state_order,
        bootstrap_samples=args.bootstrap_samples,
        serotype_min_typed=args.serotype_min_typed,
    )
    climate_summary.to_csv(ROOT / 'reports' / 'climate_preseason_state_year_summary.csv', index=False)
    serotype_summary.to_csv(ROOT / 'reports' / 'serotype_state_year_summary.csv', index=False)
    phase_control_frame.to_csv(ROOT / 'reports' / 'phase_climate_serotype_state_year.csv', index=False)
    phase_control_summary.to_csv(ROOT / 'reports' / 'phase_climate_serotype_summary.csv', index=False)
    plot_phase_control_residuals(phase_control_frame, phase_control_summary, FIGURE_DIR / 'phase_climate_serotype_residuals.png')

    spod_spectrum, spod_state_summary, spod_comparison_summary = compute_spod_outputs(
        panel=incidence_panel,
        state_order=state_order,
        robust_phase_summary=phase_summary,
        phase_onset=phase_onset,
        dmd_rank=args.hankel_rank_current,
        dmd_delay=args.hankel_delay_current,
        segment_length=args.spod_segment_length,
        overlap=args.spod_overlap,
        bootstrap_samples=args.bootstrap_samples,
        target_frequency=args.spod_target_frequency,
        transform=args.spod_transform,
    )
    spod_spectrum.to_csv(ROOT / 'reports' / 'spod_annual_spectrum.csv', index=False)
    spod_state_summary.to_csv(ROOT / 'reports' / 'spod_annual_mode_state_summary.csv', index=False)
    spod_comparison_summary.to_csv(ROOT / 'reports' / 'spod_phase_comparison_summary.csv', index=False)
    plot_spod_phase_comparison(spod_spectrum, spod_state_summary, FIGURE_DIR / 'spod_phase_comparison.png')

    uncertainty_summary = summarize_uncertainty(
        official_weekly_metrics=official_weekly_metrics,
        annual_compare=annual_compare,
        phase_long=phase_long,
        phase_summary_stats=phase_summary_stats,
        association_summary=association_summary,
        operational_summary=operational_summary,
        bootstrap_samples=args.bootstrap_samples,
    )
    uncertainty_summary.to_csv(ROOT / 'reports' / 'uncertainty_summary.csv', index=False)

    annual_corr = float(np.corrcoef(annual_compare['official_cases_annual'], annual_compare['infodengue_cases_annual'])[0, 1])
    peak_diff_median = float(np.nanmedian(annual_compare['peak_week_abs_diff']))
    assoc_row = association_summary.loc[association_summary['metric'] == 'spearman_phase_vs_median_week_20pct'].iloc[0]
    phase_adjusted_row = phase_control_summary.loc[phase_control_summary['metric'] == 'phase_effect_adjusted_weeks_per_sd'].iloc[0]
    phase_partial_corr_row = phase_control_summary.loc[phase_control_summary['metric'] == 'phase_partial_correlation_adjusted'].iloc[0]
    phase_partial_r2_row = phase_control_summary.loc[phase_control_summary['metric'] == 'phase_partial_r2_adjusted'].iloc[0]
    serotype_coverage_row = phase_control_summary.loc[phase_control_summary['metric'] == 'state_years_with_informative_serotype'].iloc[0]
    typed_fraction_row = phase_control_summary.loc[phase_control_summary['metric'] == 'mean_typed_fraction'].iloc[0]
    spod_assoc_row = spod_comparison_summary.loc[spod_comparison_summary['metric'] == 'spod_vs_official_week20_spearman'].iloc[0]
    spod_energy_row = spod_comparison_summary.loc[spod_comparison_summary['metric'] == 'spod_leading_annual_energy_fraction'].iloc[0]
    spod_alignment_row = spod_comparison_summary.loc[spod_comparison_summary['metric'] == 'spod_vs_full_window_hankel_spearman'].iloc[0]
    spod_ci_row = spod_comparison_summary.loc[spod_comparison_summary['metric'] == 'median_spod_phase_ci_width_weeks'].iloc[0]
    spatial_phase_moran_row = spatial_summary.loc[spatial_summary['metric'] == 'phase_global_moran_i'].iloc[0]
    spatial_phase_decay_row = spatial_summary.loc[spatial_summary['metric'] == 'phase_distance_decay_correlation'].iloc[0]
    spatial_onset_moran_row = spatial_summary.loc[spatial_summary['metric'] == 'official_onset_global_moran_i'].iloc[0]
    spatial_onset_decay_row = spatial_summary.loc[spatial_summary['metric'] == 'official_onset_distance_decay_correlation'].iloc[0]
    north_vs_ne = macroregion_contrasts.loc[macroregion_contrasts['compare_region'] == 'Northeast']
    north_vs_ne_diff = float(north_vs_ne['mean_difference_weeks'].iloc[0]) if not north_vs_ne.empty else np.nan
    overall_summary = {
        'rolling_best_method': str(rolling_summary.iloc[0]['method']),
        'rolling_best_mean_r2': float(rolling_summary.iloc[0]['mean_r2']),
        'rolling_hankel_seasonal_mean_r2': float(rolling_summary.loc[rolling_summary['method'] == f'Hankel DMD (rank {args.hankel_rank_seasonal}, delay {args.hankel_delay_seasonal})', 'mean_r2'].iloc[0]),
        'rolling_seasonal_autoreg_mean_r2': float(rolling_summary.loc[rolling_summary['method'] == 'Seasonal autoregression', 'mean_r2'].iloc[0]),
        'official_weekly_state_corr_mean': float(official_weekly_metrics['weekly_case_corr'].mean()),
        'official_weekly_state_corr_median': float(official_weekly_metrics['weekly_case_corr'].median()),
        'official_annual_corr_state_year': annual_corr,
        'official_peak_week_abs_diff_median': peak_diff_median,
        'phase_robust_configs': int(phase_summary_stats['n_robust_configs']),
        'phase_pairwise_rank_corr_mean': float(phase_summary_stats['mean_pairwise_phase_rank_corr']),
        'phase_median_state_sd_weeks': float(phase_summary_stats['median_state_phase_sd_weeks']),
        'phase_global_moran_i': float(spatial_phase_moran_row['estimate']),
        'phase_global_moran_i_p_permutation': float(spatial_phase_moran_row['p_permutation']),
        'phase_distance_decay_correlation': float(spatial_phase_decay_row['estimate']),
        'phase_distance_decay_p_permutation': float(spatial_phase_decay_row['p_permutation']),
        'official_onset_global_moran_i': float(spatial_onset_moran_row['estimate']),
        'official_onset_global_moran_i_p_permutation': float(spatial_onset_moran_row['p_permutation']),
        'official_onset_distance_decay_correlation': float(spatial_onset_decay_row['estimate']),
        'official_onset_distance_decay_p_permutation': float(spatial_onset_decay_row['p_permutation']),
        'phase_vs_week20_spearman': float(assoc_row['estimate']),
        'phase_vs_week20_spearman_ci_low': float(assoc_row['ci_low']),
        'phase_vs_week20_spearman_ci_high': float(assoc_row['ci_high']),
        'phase_adjusted_effect_weeks_per_sd': float(phase_adjusted_row['estimate']),
        'phase_adjusted_effect_ci_low': float(phase_adjusted_row['ci_low']),
        'phase_adjusted_effect_ci_high': float(phase_adjusted_row['ci_high']),
        'phase_adjusted_partial_correlation': float(phase_partial_corr_row['estimate']),
        'phase_adjusted_partial_correlation_ci_low': float(phase_partial_corr_row['ci_low']),
        'phase_adjusted_partial_correlation_ci_high': float(phase_partial_corr_row['ci_high']),
        'phase_adjusted_partial_r2': float(phase_partial_r2_row['estimate']),
        'phase_control_state_years_with_informative_serotype': float(serotype_coverage_row['estimate']),
        'phase_control_mean_typed_fraction': float(typed_fraction_row['estimate']),
        'lead_lag_week20_median_diff': float(operational_summary['median_lag_minus_lead_week_20pct']),
        'lead_lag_week20_ci_low': float(operational_summary['ci_low']),
        'lead_lag_week20_ci_high': float(operational_summary['ci_high']),
        'reference_macroregion': str(operational_summary['reference_region']),
        'north_vs_northeast_week20_diff': north_vs_ne_diff,
        'spod_selected_frequency_cpy': float(spod_comparison_summary.loc[spod_comparison_summary['metric'] == 'spod_selected_frequency_cpy', 'estimate'].iloc[0]),
        'spod_leading_annual_energy_fraction': float(spod_energy_row['estimate']),
        'spod_vs_full_window_hankel_spearman': float(spod_alignment_row['estimate']),
        'spod_vs_official_week20_spearman': float(spod_assoc_row['estimate']),
        'spod_vs_official_week20_ci_low': float(spod_assoc_row['ci_low']),
        'spod_vs_official_week20_ci_high': float(spod_assoc_row['ci_high']),
        'spod_median_phase_ci_width_weeks': float(spod_ci_row['estimate']),
    }
    (ROOT / 'reports' / 'submission_strengthening_summary.json').write_text(json.dumps(overall_summary, indent=2), encoding='utf-8')

    uncertainty_lookup = uncertainty_summary.set_index('metric')
    lines = [
        '# Submission-Strengthening Summary',
        '',
        '## Rolling-origin evaluation (2020-2024)',
    ]
    for row in rolling_summary.itertuples(index=False):
        lines.append(f'- {row.method}: mean R^2 = {row.mean_r2:.3f}, median R^2 = {row.median_r2:.3f}, mean corr = {row.mean_corr:.3f}')
    lines.extend([
        '',
        '## Official frozen-series validation',
        f"- Mean weekly state correlation between official frozen probable cases and InfoDengue state aggregates: {official_weekly_metrics['weekly_case_corr'].mean():.3f} [{uncertainty_lookup.loc['mean_weekly_state_correlation', 'ci_low']:.3f}, {uncertainty_lookup.loc['mean_weekly_state_correlation', 'ci_high']:.3f}]",
        f"- Correlation of annual state-year totals: {annual_corr:.3f} [{uncertainty_lookup.loc['annual_state_year_correlation', 'ci_low']:.3f}, {uncertainty_lookup.loc['annual_state_year_correlation', 'ci_high']:.3f}]",
        f"- Median absolute difference in annual peak timing: {peak_diff_median:.2f} weeks [{uncertainty_lookup.loc['median_peak_timing_absolute_difference', 'ci_low']:.2f}, {uncertainty_lookup.loc['median_peak_timing_absolute_difference', 'ci_high']:.2f}]",
        '',
        '## Phase interpretation and operational timing',
        f"- Spearman correlation between mean DMD phase and median official week reaching 20% of annual burden: {assoc_row['estimate']:.3f} [{assoc_row['ci_low']:.3f}, {assoc_row['ci_high']:.3f}]",
        f"- States in the leading DMD-phase quartile reached 20% of annual burden {operational_summary['median_lag_minus_lead_week_20pct']:.1f} weeks earlier on median than states in the lagging quartile [{operational_summary['ci_low']:.1f}, {operational_summary['ci_high']:.1f}]",
        f"- Leading-phase states: {operational_summary['lead_group_states']}",
        f"- Lagging-phase states: {operational_summary['lag_group_states']}",
        '',
        '## Spatial dependence and propagation tests',
        f"- Mean DMD phase showed positive global Moran's I = {spatial_phase_moran_row['estimate']:.3f} (permutation p {format_permutation_p_value(float(spatial_phase_moran_row['p_permutation']))}).",
        f"- Pairwise centroid distance was positively associated with absolute wrapped DMD phase difference (matrix r = {spatial_phase_decay_row['estimate']:.3f}, permutation p {format_permutation_p_value(float(spatial_phase_decay_row['p_permutation']))}).",
        f"- The validated official onset timing shared the same pattern: Moran's I = {spatial_onset_moran_row['estimate']:.3f} (p {format_permutation_p_value(float(spatial_onset_moran_row['p_permutation']))}) and distance-decay r = {spatial_onset_decay_row['estimate']:.3f} (p {format_permutation_p_value(float(spatial_onset_decay_row['p_permutation']))}).",
        '',
        '## Climate and serotype controls',
        f"- Adjusted DMD-phase effect on week reaching 20% of annual burden: {phase_adjusted_row['estimate']:.2f} weeks per SD [{phase_adjusted_row['ci_low']:.2f}, {phase_adjusted_row['ci_high']:.2f}] after preseason temperature, preseason precipitation, dominant serotype control, typed-fraction adjustment, and year fixed effects.",
        f"- Adjusted partial correlation between DMD phase and onset timing: {phase_partial_corr_row['estimate']:.3f} [{phase_partial_corr_row['ci_low']:.3f}, {phase_partial_corr_row['ci_high']:.3f}]",
        f"- Incremental variance explained by DMD phase beyond the climate and serotype controls: {phase_partial_r2_row['estimate']:.3f}",
        f"- Informative serotype assignment was available for {int(serotype_coverage_row['estimate'])} state-years, with mean typed fraction {typed_fraction_row['estimate']:.4f}.",
        '',
        '## Phase robustness across high-performing Hankel settings',
        f"- Robust configurations retained: {phase_summary_stats['n_robust_configs']}",
        f"- Mean pairwise phase-rank correlation: {phase_summary_stats['mean_pairwise_phase_rank_corr']:.3f} [{uncertainty_lookup.loc['mean_pairwise_phase_rank_correlation', 'ci_low']:.3f}, {uncertainty_lookup.loc['mean_pairwise_phase_rank_correlation', 'ci_high']:.3f}]",
        f"- Median state phase standard deviation: {phase_summary_stats['median_state_phase_sd_weeks']:.2f} weeks [{uncertainty_lookup.loc['median_state_phase_sd', 'ci_low']:.2f}, {uncertainty_lookup.loc['median_state_phase_sd', 'ci_high']:.2f}]",
        '',
        '## SPOD annual-mode confirmation',
        f"- SPOD used {int(spod_comparison_summary.loc[spod_comparison_summary['metric'] == 'spod_n_segments', 'estimate'].iloc[0])} overlapping {int(spod_comparison_summary.loc[spod_comparison_summary['metric'] == 'spod_segment_length_weeks', 'estimate'].iloc[0])}-week segments; the selected annual bin was {spod_comparison_summary.loc[spod_comparison_summary['metric'] == 'spod_selected_frequency_cpy', 'estimate'].iloc[0]:.2f} cycles/year.",
        f"- Leading SPOD annual-mode energy fraction: {spod_energy_row['estimate']:.3f} [{spod_energy_row['ci_low']:.3f}, {spod_energy_row['ci_high']:.3f}]",
        f"- Spearman agreement between SPOD phase and full-window Hankel DMD phase: {spod_alignment_row['estimate']:.3f}",
        f"- Spearman correlation between SPOD phase and official week reaching 20% of annual burden: {spod_assoc_row['estimate']:.3f} [{spod_assoc_row['ci_low']:.3f}, {spod_assoc_row['ci_high']:.3f}]",
        f"- Median SPOD 95% phase-interval width across states: {spod_ci_row['estimate']:.2f} weeks",
        '',
        '## Take',
        '- The manuscript now has a spatial main figure, uncertainty around the core validation and phase claims, and an operational timing summary tied to official early-season burden accumulation.',
        '- The main descriptive bridge is no longer abstract: the DMD phase ranking aligns strongly with the official week at which states reach 20% of their annual dengue burden.',
        '- The main forecasting message remains unchanged: seasonal autoregression is the strongest one-step predictor, while DMD is strongest as an externally validated synchrony and timing representation.',
    ])
    (ROOT / 'reports' / 'submission_strengthening_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print(json.dumps(overall_summary, indent=2))


if __name__ == '__main__':
    main()



















