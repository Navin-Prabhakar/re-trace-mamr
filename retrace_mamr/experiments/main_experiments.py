"""Phase 9: Experiment entrypoints for main evaluation, baselines, and ablations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

from retrace_mamr.eval.main_evaluation import run_main_evaluation


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else {}


def run_all_phase9_experiments(
    main_config_path: str | Path = "configs/main_evaluation.yaml",
    ablation_config_path: str | Path = "configs/ablations.yaml",
    local_files_only: bool = False,
    cache_dir: str | None = None,
) -> Dict[str, Any]:
    eval_cfg = load_yaml_config(main_config_path)
    abl_cfg = load_yaml_config(ablation_config_path)
    return run_main_evaluation(
        eval_config=eval_cfg,
        ablation_config=abl_cfg,
        run_ablations=True,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    )
