from pathlib import Path

import baycomp
import numpy as np
import pandas as pd
from scipy.stats import t

folder = Path(__file__).resolve().parent
output = folder / "results" / "comparisons"
scores = pd.read_csv(output / "fold_scores.csv")

names = {
    "qwen_0shot_mcq_a": "Zero A",
    "qwen_0shot_mcq_b": "Zero B",
    "qwen_0shot_mcq_c1": "Zero C",
    "qwen_fewshot_mcq_c1": "Few C",
    "qwen_ft_mcq_a": "LoRA A",
    "qwen_ft_mcq_b": "LoRA B",
    "qwen_ft_mcq_c1": "LoRA C",
}

pairs = [
    ("qwen_0shot_mcq_c1", "qwen_fewshot_mcq_c1"),
    ("qwen_fewshot_mcq_c1", "qwen_ft_mcq_c1"),
    ("qwen_0shot_mcq_c1", "qwen_ft_mcq_c1"),
    ("qwen_0shot_mcq_a", "qwen_ft_mcq_a"),
    ("qwen_0shot_mcq_b", "qwen_ft_mcq_b"),
    ("qwen_0shot_mcq_a", "qwen_0shot_mcq_b"),
    ("qwen_0shot_mcq_a", "qwen_0shot_mcq_c1"),
    ("qwen_0shot_mcq_b", "qwen_0shot_mcq_c1"),
    ("qwen_ft_mcq_a", "qwen_ft_mcq_b"),
    ("qwen_ft_mcq_a", "qwen_ft_mcq_c1"),
    ("qwen_ft_mcq_b", "qwen_ft_mcq_c1"),
]

expected = pd.MultiIndex.from_product(
    [[0, 3, 5], range(5)], names=["seed", "fold"]
)

rows = []

for metric in ["accuracy", "macro_f1"]:
    wide = scores.pivot(
        index=["seed", "fold"],
        columns="run_id",
        values=metric,
    ).reindex(index=expected, columns=list(names))

    if wide.isna().any().any():
        raise ValueError(f"Ontbrekende scores voor {metric}.")

    for system_a, system_b in pairs:
        values_a = wide[system_a].to_numpy()
        values_b = wide[system_b].to_numpy()

        posterior = baycomp.CorrelatedTTest(
            values_a,
            values_b,
            rope=0,
            runs=3,
        )

        mean = float(posterior.mean)
        scale = float(np.sqrt(posterior.var))
        difference = float(np.mean(values_b - values_a))

        if not np.isclose(mean, difference):
            raise ValueError("De richting van het verschil klopt niet.")

        for rope in [0.001, 0.005, 0.01]:
            if scale == 0:
                p_a = float(mean < -rope)
                p_equal = float(abs(mean) <= rope)
                p_b = float(mean > rope)
            else:
                p_a = t.cdf(-rope, posterior.df, loc=mean, scale=scale)
                p_equal = (
                    t.cdf(rope, posterior.df, loc=mean, scale=scale)
                    - p_a
                )
                p_b = t.sf(rope, posterior.df, loc=mean, scale=scale)

            if not np.isclose(p_a + p_equal + p_b, 1):
                raise ValueError("De kansen tellen niet op tot 1.")

            rows.append({
                "metric": metric,
                "system_a": system_a,
                "system_b": system_b,
                "A": names[system_a],
                "B": names[system_b],
                "rope_pp": rope * 100,
                "difference_B_minus_A_pp": difference * 100,
                "p_A_better": float(p_a),
                "p_practically_equal": float(p_equal),
                "p_B_better": float(p_b),
            })

results = pd.DataFrame(rows)
results.to_csv(output / "rope_comparisons.csv", index=False)

for metric in ["accuracy", "macro_f1"]:
    selected = results[
        (results["metric"] == metric)
        & np.isclose(results["rope_pp"], 0.5)
    ]

    table = selected[
        ["A", "B", "difference_B_minus_A_pp"]
    ].copy()

    table.columns = ["A", "B", "B-A (pp)"]
    table["P(A beter) %"] = selected["p_A_better"] * 100
    table["P(gelijkwaardig) %"] = selected["p_practically_equal"] * 100
    table["P(B beter) %"] = selected["p_B_better"] * 100

    print(f"\n{metric.upper()} — ROPE: ±0.5 procentpunt\n")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\nA = Sentence lines; B = SEP input; C = Paraphrase question.")
print("Een positief B-A verschil betekent dat de tweede variant hoger scoort.")
print("Gelijkwaardig betekent: het verschil valt binnen de gekozen ROPE.")
print("Afgeronde kansen van 100% betekenen geen absolute zekerheid.")
print(f"\nAlle drie ROPE-marges opgeslagen in: {output / 'rope_comparisons.csv'}")
