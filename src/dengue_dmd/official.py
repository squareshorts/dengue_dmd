from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import requests


OFFICIAL_URL_TEMPLATE = 'https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SINAN/Dengue/csv/DENGBR{suffix}.csv.zip'
OFFICIAL_USECOLS = ['NU_ANO', 'SEM_PRI', 'SG_UF', 'ID_MN_RESI', 'CLASSI_FIN']


def official_dengue_url(year: int) -> str:
    return OFFICIAL_URL_TEMPLATE.format(suffix=f'{year % 100:02d}')


def download_official_year(year: int, raw_dir: Path, refresh: bool = False, chunk_size: int = 1024 * 1024) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / f'DENGBR{year % 100:02d}.csv.zip'
    if destination.exists() and not refresh:
        return destination

    response = requests.get(official_dengue_url(year), stream=True, timeout=120)
    response.raise_for_status()
    with destination.open('wb') as handle:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                handle.write(chunk)
    return destination


def build_state_code_map(municipalities: pd.DataFrame) -> dict[str, str]:
    frame = municipalities[['geocode', 'uf']].copy()
    frame['state_code'] = frame['geocode'].astype(str).str.zfill(7).str[:2]
    mapping = frame.drop_duplicates('state_code').set_index('state_code')['uf'].to_dict()
    return {str(code).zfill(2): uf for code, uf in mapping.items()}


def _coerce_state_codes(chunk: pd.DataFrame) -> pd.Series:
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
    state_codes = state_codes.fillna(mun_code)
    return state_codes


def aggregate_official_year(
    zip_path: Path,
    year: int,
    state_code_to_uf: dict[str, str],
    chunksize: int = 250000,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    weekly_counts: defaultdict[tuple[str, int], int] = defaultdict(int)
    annual_counts: Counter[str] = Counter()
    diagnostics = {
        'year': year,
        'zip_path': str(zip_path),
        'rows_total': 0,
        'rows_matching_year': 0,
        'rows_excluded_discarded': 0,
        'rows_missing_week_or_state': 0,
        'rows_probable_used': 0,
    }

    for chunk in pd.read_csv(
        zip_path,
        compression='zip',
        encoding='latin1',
        usecols=OFFICIAL_USECOLS,
        dtype={column: 'string' for column in OFFICIAL_USECOLS},
        chunksize=chunksize,
        low_memory=True,
    ):
        diagnostics['rows_total'] += int(len(chunk))
        chunk.columns = [column.upper() for column in chunk.columns]

        nu_ano = pd.to_numeric(chunk['NU_ANO'], errors='coerce')
        year_mask = nu_ano == year
        diagnostics['rows_matching_year'] += int(year_mask.sum())
        if not year_mask.any():
            continue
        filtered = chunk.loc[year_mask].copy()

        classi_fin = pd.to_numeric(filtered['CLASSI_FIN'], errors='coerce')
        excluded_mask = classi_fin.isin([5, 8, 13])
        diagnostics['rows_excluded_discarded'] += int(excluded_mask.sum())
        filtered = filtered.loc[~excluded_mask].copy()
        if filtered.empty:
            continue

        state_codes = _coerce_state_codes(filtered)
        weeks = pd.to_numeric(filtered['SEM_PRI'], errors='coerce')
        ufs = state_codes.map(state_code_to_uf)
        valid = ufs.notna() & weeks.notna()
        diagnostics['rows_missing_week_or_state'] += int((~valid).sum())
        diagnostics['rows_probable_used'] += int(valid.sum())
        if not valid.any():
            continue

        valid_frame = pd.DataFrame(
            {
                'uf': ufs.loc[valid].astype(str),
                'SE': weeks.loc[valid].astype(int),
            }
        )
        grouped_weekly = valid_frame.groupby(['uf', 'SE']).size()
        for key, count in grouped_weekly.items():
            weekly_counts[key] += int(count)

        grouped_annual = valid_frame.groupby('uf').size()
        annual_counts.update({uf: int(count) for uf, count in grouped_annual.items()})

    weekly_frame = pd.DataFrame(
        [
            {'analysis_year': year, 'uf': uf, 'SE': se, 'official_cases': count}
            for (uf, se), count in sorted(weekly_counts.items())
        ]
    )
    annual_frame = pd.DataFrame(
        [
            {'analysis_year': year, 'uf': uf, 'official_cases_annual': count}
            for uf, count in sorted(annual_counts.items())
        ]
    )
    return weekly_frame, annual_frame, diagnostics
