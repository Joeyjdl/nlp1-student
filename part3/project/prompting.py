"""
PAWS pair prompt formatting, chat messages, label parse, few-shot demos.
"""
from __future__ import annotations

import random
import re

from . import config


def format_pair(s1: str, s2: str, pair_format: str | None = None) -> str:
    if pair_format is None:
        pair_format = config.DEFAULT_PAIR_FORMAT
    if pair_format not in config.PAIR_FORMATS:
        raise KeyError(f"Unknown pair_format: {pair_format}")

    if pair_format == "sentence_lines":
        return f"Sentence 1: {s1}\nSentence 2: {s2}\nAnswer:"
    if pair_format == "sep_input":
        return f"Input: {s1} [SEP] {s2}\nAnswer:"
    if pair_format == "are_paraphrases":
        return (
            f"Are these paraphrases?\n"
            f"Sentence 1: {s1}\n"
            f"Sentence 2: {s2}\n"
            f"Answer:"
        )
    raise KeyError(f"Unhandled pair_format: {pair_format}")


def label_to_letter(label: int) -> str:
    if label not in config.LABEL_TO_LETTER:
        raise KeyError(f"Unknown label: {label}")
    return config.LABEL_TO_LETTER[label]


def parse_generated_string(generated_string: str) -> int:
    text = generated_string.strip().upper()
    match = re.search(r"\b([AB])\b", text)
    if match:
        return config.LETTER_TO_LABEL[match.group(1)]
    return -1


def build_chat_messages(
    s1: str,
    s2: str,
    instruction_id: str,
    pair_format: str,
    label: int | None = None,
    system_extra: str = "",
):
    instruction = config.instruction_text(instruction_id) + system_extra
    user = format_pair(s1, s2, pair_format)
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": user},
    ]
    if label is not None:
        messages.append({"role": "assistant", "content": label_to_letter(label)})
    return messages


def few_shot_system_extra(
    training_pairs,
    pair_format: str,
    num_examples_per_class: int = 1,
    seed: int = 0,
) -> str:
    rng = random.Random(seed)
    by_label = {}
    for (s1, s2), label in training_pairs:
        by_label.setdefault(int(label), []).append((s1, s2))

    lines = ["\n\nHere are some examples of inputs and outputs:\n"]
    for label in sorted(by_label.keys()):
        pool = by_label[label]
        k = min(num_examples_per_class, len(pool))
        chosen = rng.sample(pool, k)
        letter = label_to_letter(label)
        for s1, s2 in chosen:
            lines.append(f"{format_pair(s1, s2, pair_format)} {letter}\n")
    return "".join(lines)
