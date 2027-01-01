"""Shared pytest fixtures. Makes the project root importable with plain `pytest`."""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import get_data  # noqa: E402


@pytest.fixture(scope="session")
def data():
    """Cleaned dataset bundle, loaded once for all tests."""
    return get_data()
