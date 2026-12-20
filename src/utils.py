"""Seeds and run logging.

Each run gets a folder outputs/runs/<time>_<name>/ holding config.yaml, metrics.json and
artifacts (gitignored). One summary row per run is appended to reports/results.csv
(committed), so the results table can be rebuilt from the logs.
"""
import json
import random
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
RESULTS_CSV = REPO / "reports" / "results.csv"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def git_hash() -> str:
    """Short commit hash, with '-dirty' if there are uncommitted changes to tracked files."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = git("status", "--porcelain", "--untracked-files=no")
    return git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def start_run(config: dict) -> Path:
    run_dir = REPO / "outputs" / "runs" / f"{datetime.now():%Y%m%d-%H%M%S}_{config['name']}"
    run_dir.mkdir(parents=True)
    config = {**config, "git_hash": git_hash()}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return run_dir


def finish_run(run_dir: Path, config: dict, metrics: dict) -> None:
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    row = {"run": run_dir.name, "name": config["name"], "seed": config["seed"],
           "git_hash": git_hash(), "eval_split": config["eval"]["split"],
           **{k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)}}
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd  # local import: only needed here
    old = pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(RESULTS_CSV, index=False)
