"""
Load PAWS LLM results and wire part1/part2 analysis helpers.
"""
from __future__ import annotations

from collections import OrderedDict

import pandas as pd

from part2.project.analysis import (
    avg_len_words,
    compare_pairs as _compare_pairs,
    fit_bda_from_frame,
    word_overlap,
)

from . import config, utils

__all__ = [
    "trained_run_ids",
    "load_summaries",
    "load_seed_results",
    "compare_pairs",
    "load_prediction_frame",
    "build_analysis_frame",
    "fit_bda_from_frame",
    "compare_to_part1_part2",
]


def _run_paths(run_id: str):
    run = config.run_by_id(run_id)
    key = config.run_artifact_key(run)
    return run, key


def trained_run_ids():
    return [
        run["id"]
        for run in config.RUNS
        if (config.RESULTS_DIR / config.run_artifact_key(run) / "summary.json").is_file()
    ]


def load_summaries(run_ids=None) -> pd.DataFrame:
    if run_ids is None:
        run_ids = trained_run_ids()
    rows = []
    for run_id in run_ids:
        _run, key = _run_paths(run_id)
        path = config.RESULTS_DIR / key / "summary.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        rows.append(utils.read_json(path))
    return pd.DataFrame(rows)


def load_seed_results(run_ids):
    """Accuracies in part1.baseline.analysis.make_data_frame format."""
    cv_results = OrderedDict()
    for run_id in run_ids:
        _run, key = _run_paths(run_id)
        cv_results[run_id] = []
        for seed in config.SEEDS:
            pred_root = config.PREDICTIONS_DIR / key / f"seed-{seed}"
            if not pred_root.is_dir():
                raise FileNotFoundError(f"Missing predictions under {pred_root}")
            metas = sorted(pred_root.glob("fold-*.meta.json"))
            if not metas:
                raise FileNotFoundError(f"No fold-*.meta.json under {pred_root}")
            accuracies = {}
            for meta_path in metas:
                meta = utils.read_json(meta_path)
                accuracies[str(meta["fold"])] = meta["accuracy"]
            cv_results[run_id].append({"accuracies": accuracies})
    return cv_results


def compare_pairs(cv_results, comparisons=None, rope_size=None):
    if comparisons is None:
        comparisons = config.ROPE_COMPARISONS
    if rope_size is None:
        rope_size = config.ROPE_SIZE
    return _compare_pairs(cv_results, comparisons, rope_size=rope_size)


def load_prediction_frame(run_id: str) -> pd.DataFrame:
    _run, key = _run_paths(run_id)
    rows = []
    for seed_idx, seed in enumerate(config.SEEDS):
        pred_root = config.PREDICTIONS_DIR / key / f"seed-{seed}"
        for pred_path in sorted(pred_root.glob("fold-*.json")):
            if pred_path.name.endswith(".meta.json"):
                continue
            fold = pred_path.stem.replace("fold-", "")
            preds = utils.read_json(pred_path)
            for item, row in preds.items():
                s1, s2 = row["sentence1"], row["sentence2"]
                pred = int(row["predicted_label"])
                label = int(row["label"])
                rows.append(
                    {
                        "system": run_id,
                        "seed": seed,
                        "run": seed_idx,
                        "fold": fold,
                        "item": int(item),
                        "label": label,
                        "prediction": pred,
                        "correct": int(pred == label),
                        "sentence1": s1,
                        "sentence2": s2,
                        "avg_len_words": avg_len_words(s1, s2),
                        "overlap": word_overlap(s1, s2),
                    }
                )
    return pd.DataFrame(rows)


def build_analysis_frame(run_ids) -> pd.DataFrame:
    if not run_ids:
        raise ValueError("build_analysis_frame requires at least one run id")
    frames = [load_prediction_frame(run_id) for run_id in run_ids]
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        raise ValueError("build_analysis_frame found no prediction rows")
    system_names = list(dict.fromkeys(df["system"].tolist()))
    system_to_id = {name: i for i, name in enumerate(system_names)}
    df["system_id"] = df["system"].map(system_to_id)
    return df


def compare_to_part1_part2(*_args, **_kwargs):
    raise NotImplementedError(
        "compare_to_part1_part2: wire part1/part2 summary artifacts when baselines are available"
    )
