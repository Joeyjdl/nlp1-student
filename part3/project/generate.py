import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

from part3.utils.generate import Generation as TutorialGeneration

from . import config, prompting, utils


class Generation(TutorialGeneration):
    def __init__(self, model_name: str, device: str,
                 max_new_tokens: int = 16, use_bf16: bool = True, adapter_path: str = None):
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.adapter_path = adapter_path
        self.tokenizer, self.model = self._load_tokenizer_and_model(
            model_name, use_bf16=use_bf16 and self.device == "cuda", adapter_path=adapter_path
        )
        self.model.eval()

    def _load_tokenizer_and_model(self, model_name: str, use_bf16: bool, adapter_path: str):
        kwargs = {}
        if use_bf16 and torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.bfloat16

        mid = config.model_hf_id(model_name.split("-ft")[0])

        if "ft-lora" in model_name:
            adapter_path = self.adapter_path
            base_model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)
            model = PeftModel.from_pretrained(base_model, adapter_path)
            tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        else:
            tokenizer = AutoTokenizer.from_pretrained(mid)
            model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        model.to(self.device)
        return tokenizer, model

    def _prompt_ids(self, question: str, instruction: str) -> list:
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": question},
        ]
        t = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )
        if isinstance(t, torch.Tensor):
            t = t.tolist()
        if isinstance(t, dict):
            t = t["input_ids"]
        if len(t) > 0 and isinstance(t[0], list):
            t = t[0]
        return t


def free_generation(gen):
    if gen is None:
        return
    del gen.model
    del gen.tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_predictions(
    gen,
    data,
    instruction: str,
    pair_format: str,
    seed: int,
    batch_size: int,
):
    data = list(data)
    n = len(data)
    save_data_dict = {}
    time_start = time.time()

    for start in tqdm(range(0, n, batch_size), desc="greedy"):
        batch = data[start : start + batch_size]
        pairs = [pair for pair, _ in batch]
        labels = [l for _, l in batch]
        questions = [prompting.format_pair(s1, s2, pair_format) for s1, s2 in pairs]

        _, generated_strings = gen.generate_greedy_batch(questions, instruction)

        for offset, ((s1, s2), label, generated_string) in enumerate(
            zip(pairs, labels, generated_strings)
        ):
            idx = start + offset
            save_data_dict[idx] = {
                "sentence1": s1,
                "sentence2": s2,
                "generated_string": generated_string,
                "predicted_label": prompting.parse_generated_string(generated_string),
                "label": label,
            }

    for try_count in range(config.GEN_KWARGS["invalid_retries"]):
        failed_idxs = [
            i for i in range(n)
            if save_data_dict[i]["predicted_label"] == -1
        ]
        if not failed_idxs:
            break

        for start in tqdm(
            range(0, len(failed_idxs), batch_size),
            desc=f"retry {try_count + 1}",
        ):
            batch_idxs = failed_idxs[start : start + batch_size]
            questions = [
                prompting.format_pair(
                    save_data_dict[i]["sentence1"],
                    save_data_dict[i]["sentence2"],
                    pair_format,
                )
                for i in batch_idxs
            ]

            _, generated_strings = gen.generate_samples_batch(
                questions,
                instruction,
                num_return_sequences=1,
                seed=(seed + try_count),
            )

            for i, generated_string in zip(batch_idxs, generated_strings):
                save_data_dict[i]["generated_string"] = generated_string
                save_data_dict[i]["predicted_label"] = prompting.parse_generated_string(
                    generated_string
                )

    if n == 0:
        raise ValueError("generate_predictions requires a non-empty data split")
    inference_runtime_seconds = time.time() - time_start
    runtime = {
        "inference_runtime_seconds": inference_runtime_seconds,
        "n_examples": n,
        "seconds_per_example": inference_runtime_seconds / n,
    }
    return save_data_dict, runtime


def save_predictions(results, runtime, path, meta=None):
    path = Path(path)
    utils.write_json(path, {str(k): v for k, v in results.items()})
    meta_path = path.with_suffix(".meta.json")
    utils.write_json(meta_path, {**(meta or {}), **runtime})
    return path, meta_path
