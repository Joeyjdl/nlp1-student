import os
import time

from datasets import Dataset
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

from . import config, prompting, utils


class FineTuning:
    def __init__(self, device: str, model_name: str, use_bf16: bool):
        self.device = device
        self.model_name = model_name
        self.use_bf16 = use_bf16
        self.instruction_id = next(iter(config.INSTRUCTIONS))
        self.pair_format = config.DEFAULT_PAIR_FORMAT
        self.max_length = config.SFT_KWARGS["max_length"]
        self._load_tokenizer_and_model()

    def _load_tokenizer_and_model(self):
        kwargs = {}
        if self.use_bf16 and torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.bfloat16

        mid = config.model_hf_id(self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(mid)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)
        self.model.to(self.device)

    def load_lora_config(self, r: int, lora_alpha: int, lora_dropout: float, target_modules: list[str], bias: str, task_type: str):
        self.lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias=bias,
            task_type=task_type,
        )

    def load_training_arguments(self, output_dir: str, num_train_epochs: int, per_device_train_batch_size: int,
                                per_device_eval_batch_size: int, learning_rate: float, logging_steps: int, save_strategy: str,
                                report_to: str, eval_steps: int, eval_strategy: str, save_steps: int, seed: int = 0):
        self.training_args = SFTConfig(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            learning_rate=learning_rate,
            eval_strategy=eval_strategy,
            eval_steps=eval_steps,
            save_strategy=save_strategy,
            save_steps=save_steps,
            logging_steps=logging_steps,
            report_to=report_to,
            bf16=self.use_bf16,
            seed=seed,
            disable_tqdm=False,
        )

    def _prepare_peft_model(self):
        if hasattr(self.model, "unload"):
            self.model = self.model.unload()

        self.model = get_peft_model(self.model, self.lora_config)
        self.model.to(self.device)
        self.model.print_trainable_parameters()

    def _create_text_from_example(self, example):
        (s1, s2), label = example
        return prompting.build_chat_messages(
            s1, s2, self.instruction_id, self.pair_format, label=int(label)
        )

    def _format_chat(self, example):
        return {
            "text": self.tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        }

    def _tokenize(self, example):
        return self.tokenizer(
            example["text"], truncation=True, max_length=self.max_length, padding=False
        )

    def train(self, training_set, validation_set, fold: int, output_dir: str, seed: int = 0):
        time_start = time.time()
        self._prepare_peft_model()

        n_train = len(training_set)
        n_validation = len(validation_set)
        training_set = [self._create_text_from_example(x) for x in training_set]
        validation_set = [self._create_text_from_example(x) for x in validation_set]

        training_set = {"messages": training_set}
        validation_set = {"messages": validation_set}

        training_dataset = Dataset.from_dict(training_set)
        validation_dataset = Dataset.from_dict(validation_set)

        training_dataset = training_dataset.map(self._format_chat)
        validation_dataset = validation_dataset.map(self._format_chat)

        tokenized_training_dataset = training_dataset.map(
            self._tokenize, batched=True, batch_size=16, remove_columns=training_dataset.column_names
        )
        tokenized_validation_dataset = validation_dataset.map(
            self._tokenize, batched=True, batch_size=16, remove_columns=validation_dataset.column_names
        )

        tokenized_training_dataset = tokenized_training_dataset.with_format("torch")
        tokenized_validation_dataset = tokenized_validation_dataset.with_format("torch")

        data_collator = DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm=False)

        trainer = SFTTrainer(
            model=self.model,
            args=self.training_args,
            train_dataset=tokenized_training_dataset,
            eval_dataset=tokenized_validation_dataset,
            data_collator=data_collator,
            processing_class=self.tokenizer,
        )

        trainer.train()
        finetune_runtime_seconds = time.time() - time_start

        fold_dir = f"{output_dir}/{self.model_name}-seed-{seed}-fold-{fold}"
        os.makedirs(fold_dir, exist_ok=True)
        utils.write_json(f"{fold_dir}/trainer_log_history.json", trainer.state.log_history)

        self.model.save_pretrained(f"{fold_dir}/lora-adapter")
        self.tokenizer.save_pretrained(f"{fold_dir}/lora-adapter")

        meta_data = {
            "train_config": self.training_args.to_dict(),
            "lora_config": self.lora_config.__dict__,
            "model_name": self.model_name,
            "instruction_id": self.instruction_id,
            "pair_format": self.pair_format,
            "seed": seed,
            "fold": fold,
            "finetune_runtime_seconds": finetune_runtime_seconds,
            "n_train": n_train,
            "n_validation": n_validation,
        }
        utils.write_json(f"{fold_dir}/meta_data.json", meta_data, default=str)
        return fold_dir
