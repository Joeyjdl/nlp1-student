"""
PAWS pair paraphrase consistency (DIPPER), adapted from part3/utils/paraphrase.py.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import torch

from part3.utils.paraphrase import DipperParaphraser

from . import config, utils


def _apply_target(s1: str, s2: str, paraphrase_target: str, dp: DipperParaphraser, kwargs: dict):
    s1_out = dp.paraphrase(s1, **kwargs) if paraphrase_target in ("s1", "both_indep") else s1
    s2_out = dp.paraphrase(s2, **kwargs) if paraphrase_target in ("s2", "both_indep") else s2
    return s1_out, s2_out


def build_paraphrased_split(
    validation_pairs,
    paraphrase_target: str,
    seed: int,
    output_dir,
):
    if paraphrase_target not in config.PARAPHRASE_TARGETS:
        raise KeyError(f"Unknown paraphrase_target: {paraphrase_target}")

    dipper_kwargs = config.PARAPHRASE_KWARGS.copy()
    num_samples_per_class = dipper_kwargs.pop("num_samples_per_class")
    paraphrase_model = dipper_kwargs.pop("paraphrase_model")
    if paraphrase_model != "DipperParaphraser":
        raise ValueError(f"Paraphrase model {paraphrase_model} not supported")

    output_dir = Path(output_dir)
    validation_pairs = list(validation_pairs)
    if not validation_pairs or num_samples_per_class <= 0:
        raise ValueError("Paraphrasing requires validation pairs and a positive sample count")

    rng = random.Random(seed)
    unique_labels = sorted({label for _pair, label in validation_pairs})
    sampled_indices = []
    for label in unique_labels:
        idx_class = [idx for idx, (_pair, lab) in enumerate(validation_pairs) if lab == label]
        sampled_indices.extend(rng.sample(idx_class, num_samples_per_class))

    dp = DipperParaphraser()
    torch.manual_seed(seed)
    records = []
    labelled_pairs = []
    time_start = time.time()

    for idx in sampled_indices:
        (s1, s2), label = validation_pairs[idx]
        s1_out, s2_out = _apply_target(s1, s2, paraphrase_target, dp, dipper_kwargs)
        records.append(
            {
                "sentence1": s1,
                "sentence2": s2,
                "paraphrased_sentence1": s1_out,
                "paraphrased_sentence2": s2_out,
                "label": int(label),
                "original_order_idx": idx,
                "paraphrase_target": paraphrase_target,
            }
        )
        labelled_pairs.append(((s1_out, s2_out), int(label)))

        if len(records) % 100 == 0:
            utils.write_json(output_dir / "paraphrases.json", records)

    paraphrase_runtime_seconds = time.time() - time_start
    utils.write_json(output_dir / "paraphrases.json", records)
    metadata = {
        "paraphrase_model": paraphrase_model,
        "paraphrase_target": paraphrase_target,
        "seed": seed,
        **dipper_kwargs,
        "num_samples_per_class": num_samples_per_class,
        "n_records": len(records),
        "paraphrase_runtime_seconds": paraphrase_runtime_seconds,
    }
    utils.write_json(output_dir / "metadata.json", metadata)
    return records, labelled_pairs, metadata


def consistency_rate(original_preds, paraphrase_preds, paraphrase_records):
    if not paraphrase_records:
        raise ValueError("consistency_rate requires non-empty paraphrase_records")
    n_matches = 0
    for i, record in enumerate(paraphrase_records):
        para_key = str(i)
        orig_key = str(record["original_order_idx"])
        para_row = paraphrase_preds[para_key]
        orig_row = original_preds[orig_key]
        if (
            para_row["sentence1"] != record["paraphrased_sentence1"]
            or para_row["sentence2"] != record["paraphrased_sentence2"]
            or para_row["label"] != record["label"]
        ):
            raise ValueError(f"Paraphrase prediction mismatch at index {i}")
        if (
            orig_row["sentence1"] != record["sentence1"]
            or orig_row["sentence2"] != record["sentence2"]
            or orig_row["label"] != record["label"]
        ):
            raise ValueError(f"Original prediction mismatch at index {orig_key}")

        n_matches += orig_row["predicted_label"] == para_row["predicted_label"]

    n = len(paraphrase_records)
    return {"n": n, "consistency_rate": n_matches / n, "n_matches": n_matches}
