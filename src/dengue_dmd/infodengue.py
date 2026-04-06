from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from pathlib import Path
import threading
import time

import numpy as np
import pandas as pd
import requests


BASE_URL = 'https://info.dengue.mat.br/api/alertcity'
_THREAD_LOCAL = threading.local()
_EXPECTED_COLUMNS = ['SE', 'data_iniSE', 'p_inc100k', 'casos_est', 'pop']


def _make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            'User-Agent': 'dengue-dmd-quickstart/0.2',
            'Accept': 'text/csv,application/json;q=0.9,*/*;q=0.8',
        }
    )
    return session


def _get_thread_session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, 'session', None)
    if session is None:
        session = _make_session()
        _THREAD_LOCAL.session = session
    return session


def load_capitals(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(csv_path, dtype={'geocode': str})


def fetch_city_weekly_series(
    session: requests.Session | None,
    geocode: str,
    start_year: int,
    end_year: int,
    disease: str = 'dengue',
    max_retries: int = 4,
) -> pd.DataFrame:
    params = {
        'geocode': geocode,
        'disease': disease,
        'format': 'csv',
        'ew_start': 1,
        'ew_end': 53,
        'ey_start': start_year,
        'ey_end': end_year,
    }
    active_session = session or _get_thread_session()

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = active_session.get(BASE_URL, params=params, timeout=90)
            response.raise_for_status()
            if response.text.startswith('[EE]'):
                raise ValueError(response.text.strip())

            frame = pd.read_csv(StringIO(response.text))
            if frame.empty:
                return pd.DataFrame(columns=_EXPECTED_COLUMNS)

            required = set(_EXPECTED_COLUMNS)
            missing = required.difference(frame.columns)
            if missing:
                raise ValueError(f'Missing expected InfoDengue fields for geocode {geocode}: {missing}')

            frame['SE'] = frame['SE'].astype(int)
            frame['data_iniSE'] = pd.to_datetime(frame['data_iniSE'])
            frame['p_inc100k'] = pd.to_numeric(frame['p_inc100k'], errors='coerce')
            frame['casos_est'] = pd.to_numeric(frame['casos_est'], errors='coerce')
            frame['pop'] = pd.to_numeric(frame['pop'], errors='coerce')
            frame = frame.sort_values('SE').drop_duplicates(subset='SE', keep='last')
            return frame
        except Exception as exc:
            last_error = exc
            if attempt == max_retries - 1:
                break
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f'Failed to fetch geocode {geocode}') from last_error


def build_capital_panel(
    capitals: pd.DataFrame,
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    session = _make_session()

    records: list[pd.DataFrame] = []
    for row in capitals.itertuples(index=False):
        city_frame = fetch_city_weekly_series(
            session=session,
            geocode=str(row.geocode),
            start_year=start_year,
            end_year=end_year,
        )
        city_frame['uf'] = row.uf
        city_frame['state'] = row.state
        city_frame['capital'] = row.capital
        city_frame['macroregion'] = row.macroregion
        records.append(city_frame)

    return pd.concat(records, ignore_index=True)


def panel_from_long_form(
    long_frame: pd.DataFrame,
    row_order: pd.DataFrame,
    value_col: str = 'p_inc100k',
) -> pd.DataFrame:
    panel = (
        long_frame.pivot(index='uf', columns='SE', values=value_col)
        .reindex(row_order['uf'])
        .sort_index(axis=1)
    )
    return panel


def _fetch_municipality_summary(record: tuple[str, str, str], start_year: int, end_year: int) -> dict:
    geocode, municipality, uf = record
    try:
        frame = fetch_city_weekly_series(
            session=None,
            geocode=geocode,
            start_year=start_year,
            end_year=end_year,
        )
    except Exception as exc:
        return {
            'status': 'failed',
            'geocode': geocode,
            'municipality': municipality,
            'uf': uf,
            'error': str(exc),
        }

    if frame.empty:
        return {
            'status': 'empty',
            'geocode': geocode,
            'municipality': municipality,
            'uf': uf,
        }

    pop_series = frame['pop'].dropna()
    population = float(pop_series.iloc[-1]) if not pop_series.empty else 0.0
    weekly = frame[['SE', 'data_iniSE', 'casos_est']].copy()
    weekly['casos_est'] = weekly['casos_est'].fillna(0.0)

    return {
        'status': 'ok',
        'geocode': geocode,
        'municipality': municipality,
        'uf': uf,
        'population': population,
        'weekly': weekly,
    }


def aggregate_state_from_municipalities(
    municipalities: pd.DataFrame,
    state_metadata: pd.DataFrame,
    start_year: int,
    end_year: int,
    workers: int = 16,
    cache_dir: Path | None = None,
    refresh: bool = False,
    progress_every: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache_root = cache_dir or Path('data') / 'interim' / 'state_aggregates'
    cache_root.mkdir(parents=True, exist_ok=True)

    state_info = state_metadata[['uf', 'state', 'macroregion']].drop_duplicates('uf')

    state_frames: list[pd.DataFrame] = []
    coverage_records: list[dict] = []

    for state_row in state_info.itertuples(index=False):
        uf_cache = cache_root / f'{state_row.uf}_{start_year}_{end_year}.csv'
        coverage_cache = cache_root / f'{state_row.uf}_{start_year}_{end_year}_coverage.csv'
        if uf_cache.exists() and coverage_cache.exists() and not refresh:
            state_frames.append(pd.read_csv(uf_cache, parse_dates=['data_iniSE']))
            coverage_records.extend(pd.read_csv(coverage_cache).to_dict(orient='records'))
            print(f'Loaded cached aggregate for {state_row.uf}.')
            continue

        subset = municipalities[municipalities['uf'] == state_row.uf].copy()
        total_municipalities = int(len(subset))
        totals: dict[int, float] = defaultdict(float)
        dates: dict[int, pd.Timestamp] = {}
        state_population = 0.0
        success_count = 0
        empty_count = 0
        failed_count = 0

        records = [
            (str(row.geocode), row.municipality, row.uf)
            for row in subset.itertuples(index=False)
        ]

        print(f'Fetching {total_municipalities} municipalities for {state_row.uf}...')
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_fetch_municipality_summary, record, start_year, end_year): record[0]
                for record in records
            }
            for idx, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                status = result['status']
                if status == 'ok':
                    success_count += 1
                    state_population += result['population']
                    weekly = result['weekly']
                    for row in weekly.itertuples(index=False):
                        se = int(row.SE)
                        totals[se] += float(row.casos_est)
                        dates[se] = row.data_iniSE
                elif status == 'empty':
                    empty_count += 1
                else:
                    failed_count += 1

                if idx % progress_every == 0 or idx == total_municipalities:
                    print(
                        f'  {state_row.uf}: {idx}/{total_municipalities} processed '
                        f'(ok={success_count}, empty={empty_count}, failed={failed_count})'
                    )

        if not totals:
            raise RuntimeError(f'No weekly totals were produced for {state_row.uf}.')

        sorted_weeks = sorted(totals)
        state_frame = pd.DataFrame(
            {
                'uf': state_row.uf,
                'state': state_row.state,
                'macroregion': state_row.macroregion,
                'SE': sorted_weeks,
                'data_iniSE': [dates[week] for week in sorted_weeks],
                'casos_est': [totals[week] for week in sorted_weeks],
                'pop_state': state_population,
                'n_municipalities_success': success_count,
                'n_municipalities_total': total_municipalities,
            }
        )
        if state_population > 0.0:
            state_frame['p_inc100k'] = 100000.0 * state_frame['casos_est'] / state_population
        else:
            state_frame['p_inc100k'] = np.nan

        coverage_row = {
            'uf': state_row.uf,
            'state': state_row.state,
            'macroregion': state_row.macroregion,
            'n_municipalities_total': total_municipalities,
            'n_municipalities_success': success_count,
            'n_empty': empty_count,
            'n_failed': failed_count,
            'success_fraction': success_count / total_municipalities if total_municipalities else np.nan,
            'pop_state_covered': state_population,
        }

        state_frame.to_csv(uf_cache, index=False)
        pd.DataFrame([coverage_row]).to_csv(coverage_cache, index=False)
        state_frames.append(state_frame)
        coverage_records.append(coverage_row)

    combined = pd.concat(state_frames, ignore_index=True)
    coverage = pd.DataFrame.from_records(coverage_records).sort_values('uf').reset_index(drop=True)
    return combined, coverage
