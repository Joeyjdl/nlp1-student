import json
from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent
results = folder / "results"
output = results / "comparisons"
output.mkdir(exist_ok=True)

names = {
    "qwen_0shot_mcq_a": "Zero-shot | Sentence lines",
    "qwen_0shot_mcq_b": "Zero-shot | SEP input",
    "qwen_0shot_mcq_c1": "Zero-shot | Paraphrase question",
    "qwen_fewshot_mcq_c1": "Few-shot | Paraphrase question",
    "qwen_ft_mcq_a": "LoRA | Sentence lines",
    "qwen_ft_mcq_b": "LoRA | SEP input",
    "qwen_ft_mcq_c1": "LoRA | Paraphrase question",
}

rows = []

for path in sorted((results / "predictions").glob("*/seed-*/fold-*.meta.json")):
    with path.open() as file:
        data = json.load(file)

    if data["run_id"] not in names:
        continue

    rows.append({
        "run_id": data["run_id"],
        "seed": int(data["seed"]),
        "fold": int(data["fold"]),
        "accuracy": float(data["accuracy"]),
        "macro_f1": float(data["macro_f1"]),
        "n_examples": int(data["n_examples"]),
        "inference_seconds": float(data["inference_runtime_seconds"]),
        "ms_per_example": 1000 * float(data["seconds_per_example"]),
        "training_seconds": data.get("finetune_runtime_seconds"),
    })

scores = pd.DataFrame(rows)

if scores.empty:
    raise ValueError("Geen resultaten gevonden. Controleer de resultatenmap.")

if set(scores["run_id"]) != set(names):
    raise ValueError("Niet alle zeven varianten zijn aanwezig.")

if scores.duplicated(["run_id", "seed", "fold"]).any():
    raise ValueError("Dubbele resultaten voor dezelfde variant, seed en fold.")

expected = {(seed, fold) for seed in [0, 3, 5] for fold in range(5)}

for run_id, group in scores.groupby("run_id"):
    actual = set(zip(group["seed"], group["fold"]))
    if actual != expected:
        raise ValueError(f"Onvolledige seed/fold-combinaties: {run_id}")

if scores.groupby(["seed", "fold"])["n_examples"].nunique().gt(1).any():
    raise ValueError("Verschillende evaluatiegroottes tussen varianten.")

for column in ["accuracy", "macro_f1"]:
    if not scores[column].between(0, 1).all():
        raise ValueError(f"Ongeldige waarden in {column}.")

summary = scores.groupby("run_id").agg(
    n_folds=("fold", "size"),
    accuracy_mean=("accuracy", "mean"),
    accuracy_sd=("accuracy", "std"),
    macro_f1_mean=("macro_f1", "mean"),
    macro_f1_sd=("macro_f1", "std"),
    training_seconds_mean=("training_seconds", "mean"),
    ms_per_example_mean=("ms_per_example", "mean"),
).reindex(names)

scores.to_csv(output / "fold_scores.csv", index=False)
summary.to_csv(output / "summary.csv")

table = pd.DataFrame(index=summary.index)
table["Variant"] = [names[run_id] for run_id in summary.index]
table["Accuracy (%)"] = summary["accuracy_mean"] * 100
table["SD (pp)"] = summary["accuracy_sd"] * 100
table["Macro-F1 (%)"] = summary["macro_f1_mean"] * 100
table["F1 SD (pp)"] = summary["macro_f1_sd"] * 100

print("\nControle geslaagd: 7 varianten, elk met 3 seeds x 5 folds.\n")
print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print("\nSD = standaardafwijking over de 15 fold-scores, geen betrouwbaarheidsinterval.")
print(f"\nTabellen opgeslagen in: {output}")
