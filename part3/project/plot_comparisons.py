from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent
results = folder / "results" / "comparisons"
figures = folder / "comparison_figures"
figures.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

summary = pd.read_csv(results / "summary.csv").set_index("run_id")
projects = pd.read_csv(
    results / "cross_project_comparison.csv"
).set_index("model")

systems = {
    "qwen_0shot_mcq_a": "Zero-shot A",
    "qwen_0shot_mcq_b": "Zero-shot B",
    "qwen_0shot_mcq_c1": "Zero-shot C",
    "qwen_fewshot_mcq_c1": "Few-shot C",
    "qwen_ft_mcq_a": "LoRA A",
    "qwen_ft_mcq_b": "LoRA B",
    "qwen_ft_mcq_c1": "LoRA C",
}

data = summary.loc[list(systems)]
positions = np.arange(len(data))
width = 0.36

fig, ax = plt.subplots(figsize=(11, 6))

for offset, metric, label, colour in [
    (-width / 2, "accuracy", "Accuracy", "#2764A5"),
    (width / 2, "macro_f1", "Macro-F1", "#D48027"),
]:
    bars = ax.bar(
        positions + offset,
        data[f"{metric}_mean"] * 100,
        width,
        yerr=data[f"{metric}_sd"] * 100,
        capsize=3,
        label=label,
        color=colour,
    )
    ax.bar_label(bars, fmt="%.1f", padding=5, fontsize=9)

ax.set_xticks(positions, list(systems.values()), rotation=20, ha="right")
ax.set_ylim(0, 100)
ax.set_ylabel("Score (%)")
ax.set_title("Qwen2.5-0.5B: prompting versus LoRA")
ax.legend(loc="upper left")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.text(
    0.5, 0.025,
    "Mean ± SD across 3 seeds × 5 folds; error bars are not confidence intervals.\n"
    "A: Sentence lines   B: SEP input   C: Paraphrase question",
    ha="center", fontsize=9,
)
fig.tight_layout(rect=(0, 0.11, 1, 1))

for extension in ["png", "pdf"]:
    fig.savefig(
        figures / f"qwen_comparison.{extension}",
        dpi=220, bbox_inches="tight",
    )
plt.close(fig)

selected = {
    "mlp_bow-enc_overlap_bpe-raw-vs1000-mf2":
        "P1 · MLP, BoW + overlap (raw)",
    "LSTM_without_features":
        "P1 · LSTM without features*",
    "pool_ft300":
        "P2 · Pooling + fastText",
    "lstm_ft300":
        "P2 · LSTM + fastText",
    "bilstm_ft300":
        "P2 · BiLSTM + fastText",
    "gru_ft300":
        "P2 · GRU + fastText",
    "qwen_0shot_mcq_c1":
        "P3 · Qwen zero-shot C",
    "qwen_fewshot_mcq_c1":
        "P3 · Qwen few-shot C",
    "qwen_ft_mcq_c1":
        "P3 · Qwen LoRA C",
}

data = projects.loc[list(selected)]
colours = data["project"].map({
    "P1": "#8B9098",
    "P2": "#438779",
    "P3": "#2764A5",
})

fig, ax = plt.subplots(figsize=(11, 6))
positions = np.arange(len(data))

bars = ax.barh(
    positions,
    data["accuracy_mean"] * 100,
    xerr=data["accuracy_sd"] * 100,
    capsize=3,
    color=colours,
)
ax.set_yticks(positions, list(selected.values()))
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Cross-validation accuracy (%)")
ax.set_title("Selected approaches across Projects 1–3")
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

for position, mean, sd in zip(
    positions, data["accuracy_mean"], data["accuracy_sd"]
):
    ax.text(
        100 * (mean + sd) + 0.8,
        position,
        f"{100 * mean:.2f}%",
        va="center", fontsize=10,
    )

fig.text(
    0.5, 0.025,
    "Descriptive comparison; training and model-selection procedures differ.\n"
    "Bars show mean ± SD, not confidence intervals. *P1 LSTM: 5 folds, seed 42.\n"
    "P1 MLP is a representative raw baseline; P2 uses fastText throughout; P3 uses prompt C.",
    ha="center", fontsize=9,
)
fig.tight_layout(rect=(0, 0.13, 1, 1))

for extension in ["png", "pdf"]:
    fig.savefig(
        figures / f"cross_project_comparison.{extension}",
        dpi=220, bbox_inches="tight",
    )
plt.close(fig)

print(f"Vier bestanden opgeslagen in: {figures}")
print("qwen_comparison.png / .pdf")
print("cross_project_comparison.png / .pdf")
