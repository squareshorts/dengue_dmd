from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests


IBGE_MUNICIPALITIES_URL = 'https://servicodados.ibge.gov.br/api/v1/localidades/municipios'


def load_state_metadata(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(csv_path, dtype={'geocode': str})


def _uf_info_from_item(item: dict) -> dict:
    microrregiao = item.get('microrregiao')
    if microrregiao is not None:
        return microrregiao['mesorregiao']['UF']
    return item['regiao-imediata']['regiao-intermediaria']['UF']


def fetch_ibge_municipalities() -> pd.DataFrame:
    response = requests.get(IBGE_MUNICIPALITIES_URL, timeout=120)
    response.raise_for_status()

    records = []
    for item in response.json():
        uf_info = _uf_info_from_item(item)
        records.append(
            {
                'geocode': str(item['id']),
                'municipality': item['nome'],
                'uf': uf_info['sigla'],
                'state': uf_info['nome'],
            }
        )

    frame = pd.DataFrame.from_records(records)
    frame = frame.sort_values(['uf', 'municipality']).reset_index(drop=True)
    return frame


def load_or_fetch_municipalities(cache_path: Path, refresh: bool = False) -> pd.DataFrame:
    if cache_path.exists() and not refresh:
        return pd.read_csv(cache_path, dtype={'geocode': str})

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frame = fetch_ibge_municipalities()
    frame.to_csv(cache_path, index=False)
    return frame
