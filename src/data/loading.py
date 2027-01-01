"""Low-level CSV readers for the raw Kaggle dataset and the reference tables.

Only reading is done here. Cleaning and transformation live in
``src.data.preprocessing`` so that every tab uses the same pipeline.
"""
from pathlib import Path

import pandas as pd

from src.config import RAW_DIR, REFERENCE_DIR

# Keep identifier-like columns as text so leading zeros / mixed codes survive.
_TEXT_COLUMNS = {"code": "string", "country_code": "string", "venue_code": "string"}


def read_raw_csv(filename: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Read one raw dataset CSV from ``data/raw``.

    Raises a clear error if the Kaggle dataset has not been downloaded.
    """
    path = Path(raw_dir) / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset file: {path}. Download the Kaggle dataset "
            "'piterfm/paris-2024-olympic-summer-games' into data/raw "
            "(see README.md)."
        )
    return pd.read_csv(path, dtype=_TEXT_COLUMNS)


def read_reference_csv(filename: str, reference_dir: Path = REFERENCE_DIR) -> pd.DataFrame:
    """Read one reference CSV from ``data/reference``."""
    path = Path(reference_dir) / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing reference file: {path}.")
    return pd.read_csv(path)
