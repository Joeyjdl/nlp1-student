"""
Train / generate / evaluate PAWS LLM runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import config, data, fine_tuning, generate, prompting, utils


def run_results_dir(run) -> Path:
    return config.RESULTS_DIR / config.run_artifact_key(run)


def adapter_dir_for(run, seed: int, fold: int) -> Path:
    return (
        config.ADAPTERS_DIR
        / config.run_artifact_key(run)
        / f"{run['model']}-seed-{seed}-fold-{fold}"
        / "lora-adapter"
    )


def prediction_path_for(run, seed: int, fold: int) -> Path:
    return (
        config.PREDICTIONS_DIR
        / config.run_artifact_key(run)
        / f"seed-{seed}"
        / f"fold-{fold}.json"
    )


def summary_path_for(run) -> Path:
    return run_results_dir(run) / "summary.json"


def resolve_system_instruction(run, training_pairs, seed: int) -> str:
    base = config.instruction_text(run["instruction"])
    if run["mode"] != "few-shot":
        return base
    return base + prompting.few_shot_system_extra(
        training_pairs,
        pair_format=run["pair_format"],
        num_examples_per_class=config.GEN_KWARGS["num_examples_per_class"],
        seed=seed,
    )


def finetune_seed_fold(run, training_set, validation_set, seed: int, fold: int, device, force: bool):
    out_root = config.ADAPTERS_DIR / config.run_artifact_key(run)
    fold_dir = out_root / f"{run['model']}-seed-{seed}-fold-{fold}"
    meta_path = fold_dir / "meta_data.json"
    adapter = fold_dir / "lora-adapter"
    if adapter.is_dir() and meta_path.is_file() and not force:
        print(f"[{run['id']}] seed {seed} fold {fold}: adapter exists, skip FT")
        return utils.read_json(meta_path)

    sft_kwargs = {
        k: v for k, v in config.SFT_KWARGS.items() if k not in ("max_length", "use_bf16")
    }
    use_bf16 = bool(config.SFT_KWARGS["use_bf16"] and torch.cuda.is_available())
    ft = fine_tuning.FineTuning(
        device=str(device),
        model_name=run["model"],
        use_bf16=use_bf16,
    )
    ft.instruction_id = run["instruction"]
    ft.pair_format = run["pair_format"]
    ft.max_length = config.SFT_KWARGS["max_length"]
    ft.load_lora_config(**config.LORA_KWARGS)
    ft.load_training_arguments(output_dir=str(fold_dir), seed=seed, **sft_kwargs)
    ft.train(
        training_set=training_set,
        validation_set=validation_set,
        fold=fold,
        output_dir=str(out_root),
        seed=seed,
    )
    return utils.read_json(meta_path)


def _generate_pairs(run, training_set, pairs, seed, fold, device):
    adapter_path = None
    model_name = run["model"]
    if run["mode"] == "ft":
        adapter_path = str(adapter_dir_for(run, seed, fold))
        model_name = f"{run['model']}-ft-lora"

    gen = generate.Generation(
        model_name=model_name,
        device=str(device),
        max_new_tokens=config.GEN_KWARGS["max_new_tokens"],
        adapter_path=adapter_path,
    )
    try:
        results, runtime = generate.generate_predictions(
            gen,
            pairs,
            instruction=resolve_system_instruction(run, training_set, seed),
            pair_format=run["pair_format"],
            seed=seed,
            batch_size=config.GEN_KWARGS["batch_size"],
        )
    finally:
        generate.free_generation(gen)
    return results, runtime, adapter_path


def generate_seed_fold(run, training_set, validation_set, seed: int, fold: int, device, force: bool):
    pred_path = prediction_path_for(run, seed, fold)
    meta_path = pred_path.with_suffix(".meta.json")
    if pred_path.is_file() and meta_path.is_file() and not force:
        print(f"[{run['id']}] seed {seed} fold {fold}: predictions exist, skip generate")
        return utils.read_json(pred_path), utils.read_json(meta_path)

    results, runtime, adapter_path = _generate_pairs(
        run, training_set, validation_set, seed, fold, device
    )
    meta = {
        "run_id": run["id"],
        "model": run["model"],
        "mode": run["mode"],
        "instruction": run["instruction"],
        "pair_format": run["pair_format"],
        "seed": seed,
        "fold": fold,
        "adapter_path": adapter_path,
        **utils.metrics_from_predictions(results),
    }
    generate.save_predictions(results, runtime, pred_path, meta=meta)
    return results, utils.read_json(meta_path)


def run_paraphrase(run_ids=None, device=None, force=False, splits_by_seed=None):
    runs = [run for run in _select_runs(run_ids) if run["paraphrase_target"] is not None]
    if not runs:
        return []

    from . import paraphrase

    if device is None:
        device = config.DEVICE
    if splits_by_seed is None:
        _, splits_by_seed = data.load_paws_splits()

    summaries = []
    for run in runs:
        target = run["paraphrase_target"]
        if target not in config.PARAPHRASE_TARGETS:
            raise ValueError(f"Unknown paraphrase target for {run['id']}: {target}")
        for seed, folds in zip(config.SEEDS, splits_by_seed, strict=True):
            for fold, split in folds.items():
                id_path = prediction_path_for(run, seed, fold)
                if not id_path.is_file():
                    raise FileNotFoundError(f"Missing ID predictions at {id_path}; run --mode generate first")

                relative_dir = config.paraphrase_relative_dir(run, seed, fold, target)
                output_dir = config.PARAPHRASES_DIR / relative_dir
                pred_path = config.PREDICTIONS_DIR / "paraphrases" / relative_dir / "predictions.json"
                summary_path = output_dir / "consistency.json"
                artifacts = (
                    output_dir / "paraphrases.json",
                    output_dir / "metadata.json",
                    pred_path,
                    pred_path.with_suffix(".meta.json"),
                    summary_path,
                )
                if not force and all(path.is_file() for path in artifacts):
                    if summary_path.stat().st_mtime_ns >= id_path.stat().st_mtime_ns:
                        summaries.append(utils.read_json(summary_path))
                        continue

                original_preds = utils.read_json(id_path)
                summary_path.unlink(missing_ok=True)
                records, pairs, metadata = paraphrase.build_paraphrased_split(
                    split["validation"], target, seed, output_dir
                )
                results, runtime, adapter_path = _generate_pairs(
                    run, split["training"], pairs, seed, fold, device
                )
                run_meta = {
                    "run_id": run["id"],
                    "seed": seed,
                    "fold": fold,
                    "paraphrase_target": target,
                    "adapter_path": adapter_path,
                }
                generate.save_predictions(results, runtime, pred_path, meta=run_meta)
                summary = {
                    **run_meta,
                    **runtime,
                    **paraphrase.consistency_rate(original_preds, utils.read_json(pred_path), records),
                    "paraphrase_runtime_seconds": metadata["paraphrase_runtime_seconds"],
                }
                utils.write_json(summary_path, summary)
                summaries.append(summary)
    return summaries


def summarize_seed_metas(seed_metas: list[dict]):
    acc_m, acc_s = utils.mean_std([m["accuracy"] for m in seed_metas])
    mac_m, mac_s = utils.mean_std([m["macro_f1"] for m in seed_metas])
    infer_m, infer_s = utils.mean_std(
        [m.get("inference_runtime_seconds", 0.0) for m in seed_metas]
    )
    per_m, per_s = utils.mean_std([m.get("seconds_per_example", 0.0) for m in seed_metas])
    ft_vals = [
        m.get("finetune_runtime_seconds")
        for m in seed_metas
        if m.get("finetune_runtime_seconds") is not None
    ]

    summary = {
        "n": len(seed_metas),
        "accuracy_mean": acc_m,
        "accuracy_std": acc_s,
        "macro_f1_mean": mac_m,
        "macro_f1_std": mac_s,
        "inference_runtime_seconds_mean": infer_m,
        "inference_runtime_seconds_std": infer_s,
        "seconds_per_example_mean": per_m,
        "seconds_per_example_std": per_s,
    }
    if ft_vals:
        ft_m, ft_s = utils.mean_std(ft_vals)
        summary["finetune_runtime_seconds_mean"] = ft_m
        summary["finetune_runtime_seconds_std"] = ft_s
    return summary


def run_one(run, splits_by_seed, device=None, force=False, do_finetune=True, do_generate=True):
    if device is None:
        device = config.DEVICE

    summary_path = summary_path_for(run)
    if summary_path.is_file() and not force and do_finetune and do_generate:
        print(f"=== Run {run['id']}: summary exists, skipping (use --force) ===")
        return utils.read_json(summary_path)

    print(
        f"=== Run {run['id']}: model={run['model']} mode={run['mode']} "
        f"instruction={run['instruction']} pair_format={run['pair_format']} ==="
    )

    seed_metas = []
    for seed_idx, seed in enumerate(config.SEEDS):
        fold_metas = []
        for fold, split in splits_by_seed[seed_idx].items():
            ft_meta = None
            if run["mode"] == "ft" and do_finetune:
                ft_meta = finetune_seed_fold(
                    run, split["training"], split["validation"], seed, fold, device, force
                )

            if do_generate:
                _results, gen_meta = generate_seed_fold(
                    run, split["training"], split["validation"], seed, fold, device, force
                )
                if ft_meta is not None:
                    gen_meta = {
                        **gen_meta,
                        "finetune_runtime_seconds": ft_meta.get("finetune_runtime_seconds"),
                    }
                    utils.write_json(
                        prediction_path_for(run, seed, fold).with_suffix(".meta.json"),
                        gen_meta,
                    )
                fold_metas.append(gen_meta)

        if fold_metas:
            seed_summary = summarize_seed_metas(fold_metas)
            seed_summary["seed"] = seed
            seed_metas.append(seed_summary)
            utils.write_json(
                run_results_dir(run) / f"seed-{seed}" / "seed_summary.json",
                seed_summary,
            )

    if not do_generate:
        return None

    if not seed_metas:
        raise ValueError(f"run_one produced no seed metrics for {run['id']}")

    summary = summarize_seed_metas(
        [
            {
                "accuracy": s["accuracy_mean"],
                "macro_f1": s["macro_f1_mean"],
                "inference_runtime_seconds": s["inference_runtime_seconds_mean"],
                "seconds_per_example": s["seconds_per_example_mean"],
                "finetune_runtime_seconds": s.get("finetune_runtime_seconds_mean"),
            }
            for s in seed_metas
        ]
    )
    summary.update(
        {
            "run_id": run["id"],
            "model": run["model"],
            "mode": run["mode"],
            "instruction": run["instruction"],
            "pair_format": run["pair_format"],
            "use_cv": config.USE_CV,
            "seeds": list(config.SEEDS),
        }
    )
    utils.write_json(summary_path, summary)
    print(
        f"[{run['id']}] acc {summary['accuracy_mean']:.4f}±{summary['accuracy_std']:.4f} | "
        f"macro_f1 {summary['macro_f1_mean']:.4f}±{summary['macro_f1_std']:.4f}"
    )
    return summary


def _select_runs(run_ids):
    if run_ids is None:
        return config.enabled_runs()
    return [config.run_by_id(run_id) for run_id in dict.fromkeys(run_ids)]


def run_enabled(
    run_ids=None,
    device=None,
    force=False,
    do_finetune=True,
    do_generate=True,
    splits_by_seed=None,
):
    runs = _select_runs(run_ids)

    if device is None:
        device = config.DEVICE
    if splits_by_seed is None:
        _outcome_space, splits_by_seed = data.load_paws_splits()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []
    for run in runs:
        summary = run_one(
            run,
            splits_by_seed,
            device=device,
            force=force,
            do_finetune=do_finetune and run["mode"] == "ft",
            do_generate=do_generate,
        )
        if summary is not None:
            summaries.append(summary)
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description="PAWS LLM experiments")
    parser.add_argument("--run-id", action="append", dest="run_ids", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--mode",
        choices=["all", "finetune", "generate", "eval", "paraphrase"],
        default="all",
    )
    args = parser.parse_args(argv)
    device = torch.device(args.device) if args.device else config.DEVICE

    if args.mode == "paraphrase":
        summaries = run_paraphrase(run_ids=args.run_ids, device=device, force=args.force)
        print(json.dumps(summaries, indent=2))
        return

    if args.mode == "eval":
        runs = (
            [config.run_by_id(r) for r in args.run_ids]
            if args.run_ids
            else config.enabled_runs()
        )
        for run in runs:
            path = summary_path_for(run)
            if path.is_file():
                print(json.dumps(utils.read_json(path), indent=2))
            else:
                print(f"No summary for {run['id']}")
        return

    run_enabled(
        run_ids=args.run_ids,
        device=device,
        force=args.force,
        do_finetune=args.mode in ("all", "finetune"),
        do_generate=args.mode in ("all", "generate"),
    )


if __name__ == "__main__":
    main()
