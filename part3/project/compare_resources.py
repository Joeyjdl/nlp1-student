from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent
output = folder / "results" / "comparisons"

summary = pd.read_csv(output / "summary.csv")
rope = pd.read_csv(output / "rope_comparisons.csv")

names = {
    "qwen_0shot_mcq_a": "Zero-shot A",
    "qwen_0shot_mcq_b": "Zero-shot B",
    "qwen_0shot_mcq_c1": "Zero-shot C",
    "qwen_fewshot_mcq_c1": "Few-shot C",
    "qwen_ft_mcq_a": "LoRA A",
    "qwen_ft_mcq_b": "LoRA B",
    "qwen_ft_mcq_c1": "LoRA C",
}

table = pd.DataFrame()
table["Variant"] = summary["run_id"].map(names)
table["Accuracy (%)"] = summary["accuracy_mean"] * 100
table["Macro-F1 (%)"] = summary["macro_f1_mean"] * 100
table["Fine-tuning min/model"] = summary["training_seconds_mean"] / 60
table["Voorspeltijd ms/voorbeeld"] = summary["ms_per_example_mean"]

no_training = ~summary["run_id"].str.startswith("qwen_ft_")
table.loc[no_training, "Fine-tuning min/model"] = 0

table.to_csv(output / "resource_comparison.csv", index=False)

print("\nPRESTATIES EN REKENKOSTEN\n")
print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\nTrainingstijd is gemiddeld per getraind model, niet voor alle 15 samen.")
print("0 betekent geen taakgerichte fine-tuning; pretraining is niet meegerekend.")
print("Voorspeltijd is gemeten in batches, inclusief eventuele retries.")
print("Dit is geen meting van de wachttijd van één losse gebruikersaanvraag.")

selected = rope[
    rope["system_a"].str.startswith("qwen_ft_")
    & rope["system_b"].str.startswith("qwen_ft_")
].copy()

selected["P(gelijkwaardig) %"] = selected["p_practically_equal"] * 100

sensitivity = selected.pivot(
    index=["metric", "A", "B"],
    columns="rope_pp",
    values="P(gelijkwaardig) %",
)

print("\nLoRA-PROMPTVARIANTEN: GEVOELIGHEID VOOR DE ROPE-MARGE\n")
print("Kolommen = marge in procentpunten; waarden = kans op gelijkwaardigheid.\n")
print(sensitivity.to_string(float_format=lambda x: f"{x:.3f}"))

sensitivity.to_csv(output / "lora_rope_sensitivity.csv")
