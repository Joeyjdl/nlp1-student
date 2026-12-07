"""
Settings for PAWS LLM experiments (part3 project).

Change values here and re-run training or analysis.
"""
from collections import OrderedDict
from pathlib import Path

import torch

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
RESULTS_DIR = PACKAGE_DIR / "results"
ADAPTERS_DIR = RESULTS_DIR / "adapters"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
PARAPHRASES_DIR = RESULTS_DIR / "paraphrases"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [0, 3, 5]
USE_CV = True
NUM_FOLDS = 5

LABEL_TO_LETTER = {0: "A", 1: "B"}
LETTER_TO_LABEL = {"A": 0, "B": 1}
LABEL_NAMES = {0: "not paraphrase", 1: "paraphrase"}

PAIR_FORMATS = OrderedDict([
    ("sentence_lines", {
        "description": "Sentence 1 / Sentence 2 lines",
    }),
    ("sep_input", {
        "description": "Input: s1 [SEP] s2",
    }),
    ("are_paraphrases", {
        "description": "Are these paraphrases? + Sentence 1 / Sentence 2",
    }),
])
DEFAULT_PAIR_FORMAT = "are_paraphrases"

INSTRUCTIONS = OrderedDict([
    ("binary_mcq", {
        "text": (
            "You are a bot that decides whether two sentences are paraphrases of each other. "
            "The options are: (A) not paraphrase, (B) paraphrase. "
            "Just respond with the letter of the answer (A/B)."
        ),
    }),
    ("binary_yesno_style", {
        "text": (
            "Decide if the two sentences mean the same thing. "
            "Reply with only A if they do not, or B if they do."
        ),
    }),
    ("binary_word_order", {
        "text": (
            "You are a bot that decides whether two sentences are paraphrases of each other. "
            "Pay close attention to word order and who did what to whom. "
            "The same words in a different order can change the meaning, "
            "but a change in word order does not always change the meaning. "
            "The options are: (A) not paraphrase, (B) paraphrase. "
            "Just respond with the letter of the answer (A/B)."
        ),
    }),
])

MODELS = OrderedDict([
    ("qwen-0.5b-instruct", {
        "hf_id": "Qwen/Qwen2.5-0.5B-Instruct",
    }),
    ("llama-3b-instruct", {
        "hf_id": "meta-llama/Llama-3.2-3B-Instruct",
    }),
])

LORA_KWARGS = {
    "r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "bias": "none",
    "task_type": "CAUSAL_LM",
}

SFT_KWARGS = {
    "num_train_epochs": 1,
    "per_device_train_batch_size": 64,
    "per_device_eval_batch_size": 64,
    "learning_rate": 2e-4,
    "logging_steps": 1000,
    "save_strategy": "epoch",
    "report_to": "none",
    "eval_steps": 1000,
    "eval_strategy": "steps",
    "save_steps": 1000,
    "max_length": 256,
    "use_bf16": True,
}

GEN_KWARGS = {
    "max_new_tokens": 16,
    "batch_size": 16,
    "invalid_retries": 3,
}

PARAPHRASE_TARGETS = ("s1", "s2", "both_indep")
DEFAULT_PARAPHRASE_TARGET = "both_indep"

PARAPHRASE_KWARGS = {
    "paraphrase_model": "DipperParaphraser",
    "lex_diversity": 40,
    "order_diversity": 20,
    "top_p": 0.75,
    "top_k": None,
    "max_length": 512,
    "do_sample": True,
    "num_samples_per_class": 100,
}

ROPE_SIZE = 0.005
ROPE_COMPARISONS = [
    ("qwen_0shot_mcq_c1", "qwen_fewshot_mcq_c1"),
    ("qwen_fewshot_mcq_c1", "qwen_ft_mcq_c1"),
    ("qwen_0shot_mcq_c1", "qwen_ft_mcq_c1"),
]

RUNS = [
    {
        "id": "qwen_0shot_mcq_c1",
        "model": "qwen-0.5b-instruct",
        "mode": "0-shot",
        "instruction": "binary_mcq",
        "pair_format": "are_paraphrases",
        "paraphrase_target": DEFAULT_PARAPHRASE_TARGET,
        "enabled": True,
    },
    {
        "id": "qwen_fewshot_mcq_c1",
        "model": "qwen-0.5b-instruct",
        "mode": "few-shot",
        "instruction": "binary_mcq",
        "pair_format": "are_paraphrases",
        "num_examples_per_class": 1,
        "paraphrase_target": DEFAULT_PARAPHRASE_TARGET,
        "enabled": True,
    },
    {
        "id": "qwen_ft_mcq_c1",
        "model": "qwen-0.5b-instruct",
        "mode": "ft",
        "instruction": "binary_mcq",
        "pair_format": "are_paraphrases",
        "paraphrase_target": DEFAULT_PARAPHRASE_TARGET,
        "enabled": True,
    },
    {
        "id": "qwen_0shot_binary_yesno_style",
        "model": "qwen-0.5b-instruct",
        "mode": "0-shot",
        "instruction": "binary_yesno_style",
        "pair_format": "are_paraphrases",
        "paraphrase_target": None,
        "enabled": True,
    },
    {
        "id": "qwen_ft_binary_yesno_style",
        "model": "qwen-0.5b-instruct",
        "mode": "ft",
        "instruction": "binary_yesno_style",
        "pair_format": "are_paraphrases",
        "paraphrase_target": None,
        "enabled": True,
    },
    {
        "id": "qwen_0shot_binary_word_order",
        "model": "qwen-0.5b-instruct",
        "mode": "0-shot",
        "instruction": "binary_word_order",
        "pair_format": "are_paraphrases",
        "paraphrase_target": None,
        "enabled": True,
    },
    {
        "id": "qwen_ft_binary_word_order",
        "model": "qwen-0.5b-instruct",
        "mode": "ft",
        "instruction": "binary_word_order",
        "pair_format": "are_paraphrases",
        "paraphrase_target": None,
        "enabled": True,
    },
    *[
        {
            "id": f"qwen_fewshot_mcq_c1_{count}pc",
            "model": "qwen-0.5b-instruct",
            "mode": "few-shot",
            "instruction": "binary_mcq",
            "pair_format": "are_paraphrases",
            "num_examples_per_class": count,
            "paraphrase_target": None,
            "enabled": True,
        }
        for count in (2, 4)
    ],
    *[
        {
            "id": f"qwen_ft_fewshot_mcq_c1_{count}pc",
            "model": "qwen-0.5b-instruct",
            "mode": "ft-few-shot",
            "instruction": "binary_mcq",
            "pair_format": "are_paraphrases",
            "num_examples_per_class": count,
            "adapter_run_id": "qwen_ft_mcq_c1",
            "paraphrase_target": None,
            "enabled": True,
        }
        for count in (1, 2, 4)
    ],
    {
        "id": "qwen_0shot_mcq_a",
        "model": "qwen-0.5b-instruct",
        "mode": "0-shot",
        "instruction": "binary_mcq",
        "pair_format": "sentence_lines",
        "paraphrase_target": None,
        "enabled": True,
    },
    {
        "id": "qwen_0shot_mcq_b",
        "model": "qwen-0.5b-instruct",
        "mode": "0-shot",
        "instruction": "binary_mcq",
        "pair_format": "sep_input",
        "paraphrase_target": None,
        "enabled": True,
    },
    {
        "id": "qwen_ft_mcq_a",
        "model": "qwen-0.5b-instruct",
        "mode": "ft",
        "instruction": "binary_mcq",
        "pair_format": "sentence_lines",
        "paraphrase_target": None,
        "enabled": True,
    },
    {
        "id": "qwen_ft_mcq_b",
        "model": "qwen-0.5b-instruct",
        "mode": "ft",
        "instruction": "binary_mcq",
        "pair_format": "sep_input",
        "paraphrase_target": None,
        "enabled": True,
    },
    {
        "id": "llama_0shot_mcq_c1",
        "model": "llama-3b-instruct",
        "mode": "0-shot",
        "instruction": "binary_mcq",
        "pair_format": "are_paraphrases",
        "paraphrase_target": None,
        "enabled": False,
    },
    {
        "id": "llama_ft_mcq_c1",
        "model": "llama-3b-instruct",
        "mode": "ft",
        "instruction": "binary_mcq",
        "pair_format": "are_paraphrases",
        "paraphrase_target": None,
        "enabled": False,
    },
]


def enabled_runs():
    return [run for run in RUNS if run["enabled"]]


def run_by_id(run_id: str):
    for run in RUNS:
        if run["id"] == run_id:
            return run
    raise KeyError(f"Unknown run id: {run_id}")


def instruction_text(instruction_id: str) -> str:
    if instruction_id not in INSTRUCTIONS:
        raise KeyError(f"Unknown instruction id: {instruction_id}")
    return INSTRUCTIONS[instruction_id]["text"]


def model_hf_id(model_key: str) -> str:
    if model_key not in MODELS:
        raise KeyError(f"Unknown model: {model_key}")
    return MODELS[model_key]["hf_id"]


def run_artifact_key(run) -> str:
    """Unique results directory for a run (id + model/mode/instruction/pair_format)."""
    return "__".join(
        [
            run["id"],
            run["model"],
            run["mode"],
            run["instruction"],
            run["pair_format"],
        ]
    )


def paraphrase_setting_key() -> str:
    """Unique slug for global DIPPER / sampling settings."""
    kw = PARAPHRASE_KWARGS
    top_k = "none" if kw["top_k"] is None else str(kw["top_k"])
    return "__".join(
        [
            kw["paraphrase_model"],
            f"lex{kw['lex_diversity']}",
            f"ord{kw['order_diversity']}",
            f"topp{kw['top_p']}",
            f"topk{top_k}",
            f"maxlen{kw['max_length']}",
            f"sample{int(bool(kw['do_sample']))}",
            f"n{kw['num_samples_per_class']}",
        ]
    )


def paraphrase_relative_dir(run, seed: int, fold: int, target: str) -> Path:
    return (
        Path(run_artifact_key(run))
        / f"seed-{seed}"
        / f"fold-{fold}"
        / target
        / paraphrase_setting_key()
    )


def validate_run_configs():
    ids = [run["id"] for run in RUNS]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate run ids in RUNS: {ids}")
    keys = [run_artifact_key(run) for run in RUNS]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate run artifact keys in RUNS: {keys}")


validate_run_configs()
