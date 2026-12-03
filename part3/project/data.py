"""
PAWS split loading for part3 LLM experiments.

Default: official train/validation per seed (no CV).
Optional: 5-fold CV over pooled train+validation (config.USE_CV).
"""
from __future__ import annotations

from part1 import experiment as part1_experiment
from part1.baseline import data as paws_data

from . import config


def load_paws_splits(use_cv: bool | None = None, seeds=None, num_folds: int | None = None):
    """
    Returns (outcome_space, splits_by_seed).

    splits_by_seed: list aligned with seeds; each entry is
    {fold: {"training": ..., "validation": ..., ...}}.
    When use_cv is False, each seed has a single fold 0 with official PAWS splits.
    """
    if use_cv is None:
        use_cv = config.USE_CV
    if seeds is None:
        seeds = list(config.SEEDS)
    if num_folds is None:
        num_folds = config.NUM_FOLDS

    labeled, _unlabeled = paws_data.download_paws()
    outcome_space = paws_data.paws_outcome_space
    train_pairs = paws_data.to_pairs(labeled["train"])
    val_pairs = paws_data.to_pairs(labeled["validation"])

    splits_by_seed = []
    if use_cv:
        pooled = train_pairs + val_pairs
        for seed in seeds:
            splits_by_seed.append(
                part1_experiment.cross_validation_split(pooled, k=num_folds, seed=seed)
            )
    else:
        for _seed in seeds:
            splits_by_seed.append(
                {
                    0: {
                        "training": list(train_pairs),
                        "validation": list(val_pairs),
                    }
                }
            )
    return outcome_space, splits_by_seed
