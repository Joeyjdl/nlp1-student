# Project 3 comparisons

## Scope and evaluation

Seven Qwen2.5-0.5B-Instruct configurations:
zero-shot A/B/C, few-shot C, and LoRA A/B/C.

A = sentence lines; B = SEP input; C = paraphrase question.
These variants change the input format, not the system instruction.
Few-shot C uses one training example per class: two demonstrations total.

Each configuration has 3 seeds x 5 folds.
Means and sample standard deviations are calculated over 15 fold scores.
SD describes variation; it is not a confidence interval.

## Results

| Configuration | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| Zero-shot A | 45.85 | 39.70 |
| Zero-shot B | 44.27 | 31.26 |
| Zero-shot C | 45.05 | 37.35 |
| Few-shot C | 56.15 | 43.41 |
| LoRA A | 87.31 | 87.10 |
| LoRA B | 87.32 | 87.12 |
| LoRA C | 87.37 | 87.16 |

For format C, few-shot improves accuracy by 11.10 percentage points over
zero-shot. LoRA improves accuracy by 31.22 points over few-shot and
42.32 points over zero-shot.

LoRA C has the highest observed mean. This does not establish that it
is meaningfully better than LoRA A or B.

## Uncertainty

Paired Bayesian correlated t-tests compare matching seed/fold scores,
accounting for the repeated cross-validation structure with three runs.
The 15 fold scores are not treated as independent observations.

ROPE margins: +/-0.1, +/-0.5 and +/-1.0 percentage points.
At +/-0.5 points, all LoRA-format pairs have more than 99.8% posterior
probability of practical equivalence for accuracy and macro-F1.
At +/-0.1 points, these probabilities are approximately 56-67%.

Practical equivalence depends on the chosen margin and statistical
assumptions. Rounded probabilities of 100% are not absolute certainty.
Similar aggregate scores do not imply identical predictions.

## Computational costs

Mean fine-tuning time: 7.3-7.7 minutes per LoRA model.
Recorded LoRA inference: 3.32-3.41 ms/example.
Recorded few-shot C inference: 4.78 ms/example.

These are batch inference measurements, including any retries,
not single-request latencies. Fine-tuning times exclude pretraining.
Zero-shot and few-shot require no task-specific fine-tuning.

These measurements do not establish that LoRA is cheaper than an earlier
GRU or LSTM. That requires comparable hardware and timing procedures.

## Earlier projects

The strongest recorded P2 CV mean in the extracted results is gru_ft300:
85.90% accuracy. LoRA C achieves 87.37%, a descriptive gain of 1.47 points.

Earlier scores come from stored repository results, including saved
notebook tables. Training and model-selection procedures differ.
Complete matching earlier fold scores are unavailable to this analysis,
so no new paired cross-project ROPE test is reported.

The P1 LSTM uses seed 42 and five folds, with different folds and training.
The P1 baselines included here use the overlap-pair representation.
Older notebook tables contain rounded values.
The figure shows selected approaches; the CSV contains all extracted models.

Pending clarification: the shared presentation reports 79.1% for a P2 GRU.
Its evaluation source has not yet been reconciled with the stored 85.90%
CV result. These must not be presented as the same evaluation.

## Files

- compare_results.py: validate coverage and summarize fold scores.
- compare_rope.py: paired comparisons using three ROPE margins.
- compare_resources.py: recorded costs and ROPE sensitivity.
- compare_projects.py: descriptive cross-project comparison.
- plot_comparisons.py: generate figures.
- comparison_tables/: exported tables for review.
- comparison_figures/: figures in PNG and PDF format.

## Reproduction

Run all commands from the repository root.

Install dependencies:
    python -m pip install numpy pandas scipy matplotlib baycomp

The original Qwen result files must be present under part3/project/results/,
including prediction metadata in its original directory structure.
These large input files are not included in this contribution.
The exported tables and figures can be reviewed without them.

Run in this order:
    python part3/project/compare_results.py
    python part3/project/compare_rope.py
    python part3/project/compare_resources.py
    python part3/project/compare_projects.py
    python part3/project/plot_comparisons.py

Generated tables are written to results/comparisons/.
Figures are written to comparison_figures/.
The tracked comparison_tables/ directory is a snapshot: after rerunning,
copy the six generated CSV files from results/comparisons/ into it.

## Pending experiments

Additional instruction, demonstration-count, larger-model and OOD
experiments discussed by the group are not included in this snapshot.
Check their results and evaluation setup before integrating them.
