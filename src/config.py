"""Project-wide configuration: paths, constants and colour palette.

All paths are relative to the project root, so the application does not
depend on any machine-specific absolute path.
"""
from pathlib import Path

import pandas as pd

# Project layout -------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
REFERENCE_DIR = DATA_DIR / "reference"

# Competition timeline (Paris 2024) ------------------------------------------
# Reference date used to compute athlete ages: the start of the Games.
GAMES_START = pd.Timestamp("2024-07-26")
GAMES_END = pd.Timestamp("2024-08-11")

# Medal vocabulary used in the Kaggle dataset --------------------------------
MEDAL_TYPES = ["Gold Medal", "Silver Medal", "Bronze Medal"]
MEDAL_SHORT = {"Gold Medal": "Gold", "Silver Medal": "Silver", "Bronze Medal": "Bronze"}
MEDAL_RANK = {"Gold Medal": 1, "Silver Medal": 2, "Bronze Medal": 3}

# Colour palette (Olympic-inspired, not official branding) -------------------
NAVY = "#0B1F3A"
BLUE = "#0057B8"
SKY = "#00A9CE"
GOLD = "#FFB81C"
SILVER = "#9AA5B1"
BRONZE = "#C67C3E"
GREEN = "#00A651"
PURPLE = "#7B4FA0"
RED = "#EE334E"

MEDAL_COLORS = {"Gold Medal": GOLD, "Silver Medal": SILVER, "Bronze Medal": BRONZE}
PALETTE = [BLUE, GREEN, RED, GOLD, PURPLE, SKY, "#FC8B3C", "#5C6B7A", "#B5A642", "#009B77"]
GENDER_COLORS = {"Male": BLUE, "Female": PURPLE}

FONT_FAMILY = "Inter, Segoe UI, Helvetica, Arial, sans-serif"
