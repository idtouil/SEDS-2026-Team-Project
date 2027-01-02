"""W&B hyperparameter sweep agent for the Paris 2024 RandomForest model.

Create the sweep once (online W&B):
    .venv\\Scripts\\wandb.exe sweep sweeps/rf_sweep.yaml

Then run the agent with the returned sweep ID:
    .venv\\Scripts\\python.exe scripts/sweep_agent.py <sweep_id> [count]

The agent also starts the same trial function when W&B calls the script
directly as the sweep program (``WANDB_SWEEP_ID`` is set by the agent).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import wandb  # noqa: E402

from src.ml.train import sweep_train  # noqa: E402


def main() -> None:
    if os.getenv("WANDB_SWEEP_ID"):
        sweep_train()
        return

    if len(sys.argv) < 2:
        print("Usage: python scripts/sweep_agent.py <sweep_id> [count]")
        raise SystemExit(1)

    sweep_id = sys.argv[1]
    count = int(sys.argv[2]) if len(sys.argv) > 2 else None
    wandb.agent(sweep_id, function=sweep_train, count=count)


if __name__ == "__main__":
    main()
