import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2]
output = root / "part3/project/results/comparisons"
rows = []


def read_cv_table(relative_path):
    notebook = json.loads((root / relative_path).read_text())
    matches = []

    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))

        if not all(word in source for word in [
            "groupby", "accuracy", "agg", "mean", "std"
        ]):
            continue

        for item in cell.get("outputs", []):
            content = item.get("data", {}).get("text/html", "")
            if isinstance(content, list):
                content = "".join(content)

            bodies = re.findall(
                r"<tbody>(.*?)</tbody>", content, flags=re.S
            )

            for body in bodies:
                for row in re.findall(
                    r"<tr[^>]*>(.*?)</tr>", body, flags=re.S
                ):
                    values = re.findall(
                        r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.S
                    )
                    values = [
                        html.unescape(re.sub(r"<[^>]+>", "", value)).strip()
                        for value in values
                    ]
                    if len(values) == 3:
                        matches.append({
                            "model": values[0],
                            "accuracy_mean": float(values[1]),
                            "accuracy_sd": float(values[2]),
                        })

    if not matches:
        raise ValueError(f"Geen opgeslagen CV-tabel in {relative_path}")

    return matches


sources = [
    ("P1", "part1/baseline/baseline.ipynb", 8),
    ("P2", "part2/project/project.ipynb", 13),
]

for project, path, expected_count in sources:
    records = read_cv_table(path)

    if len(records) != expected_count:
        raise ValueError(
            f"{path}: verwacht {expected_count} modellen, "
            f"gevonden {len(records)}."
        )

    for record in records:
        rows.append({
            "project": project,
            **record,
            "evaluation": "3 seeds x 5 folds",
            "source": path,
        })

lstm_path = "part1/lstm/lstm_cv_5fold_seed42.json"
lstm = json.loads((root / lstm_path).read_text())

for name, values in lstm["accuracies"].items():
    rows.append({
        "project": "P1",
        "model": f"LSTM_{name}",
        "accuracy_mean": float(np.mean(values)),
        "accuracy_sd": float(np.std(values, ddof=1)),
        "evaluation": "seed 42 x 5 folds",
        "source": lstm_path,
    })

current = pd.read_csv(output / "summary.csv")

for record in current.to_dict("records"):
    rows.append({
        "project": "P3",
        "model": record["run_id"],
        "accuracy_mean": record["accuracy_mean"],
        "accuracy_sd": record["accuracy_sd"],
        "evaluation": "3 seeds x 5 folds",
        "source": "part3/project/results/comparisons/summary.csv",
    })

comparison = pd.DataFrame(rows)
comparison.to_csv(output / "cross_project_comparison.csv", index=False)

table = comparison[
    ["project", "model", "accuracy_mean", "accuracy_sd", "evaluation"]
].copy()

table["accuracy_mean"] *= 100
table["accuracy_sd"] *= 100
table.columns = ["Project", "Model", "Accuracy (%)", "SD (pp)", "Evaluatie"]

print("\nVERGELIJKING TUSSEN PROJECTEN\n")
print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

best_p2 = comparison[comparison["project"] == "P2"].sort_values(
    "accuracy_mean", ascending=False
).iloc[0]

lora_c = comparison[
    comparison["model"] == "qwen_ft_mcq_c1"
].iloc[0]

difference = 100 * (
    lora_c["accuracy_mean"] - best_p2["accuracy_mean"]
)

print(f"\nHoogste opgeslagen P2 CV-gemiddelde: {best_p2['model']}")
print(f"Verschil LoRA C minus dit P2-model: {difference:.3f} procentpunt.")

print("\nDit is een beschrijvende vergelijking, geen nieuwe gepaarde ROPE-test.")
print("SD toont spreiding, niet een betrouwbaarheidsinterval.")
print("P1-baselines in deze tabel gebruiken de overlap-pairrepresentatie.")
print("De P1-LSTM gebruikt andere folds en een eigen trainingsprocedure.")
print("Oudere notebooktabellen bevatten afgeronde scores.")
