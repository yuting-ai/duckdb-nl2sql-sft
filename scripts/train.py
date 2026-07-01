from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from dotenv import load_dotenv
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
DEFAULT_TRAIN_FILE = Path("data/train/duckdb_sql_sft_train.jsonl")
DEFAULT_VALIDATION_FILE = Path("data/train/duckdb_sql_sft_validation.jsonl")
DEFAULT_OUTPUT_DIR = Path("outputs/adapter")
DEFAULT_WANDB_DIR = Path(".wandb")
DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def configure_wandb(project: str, mode: str) -> None:
    load_dotenv()
    DEFAULT_WANDB_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WANDB_DIR", str(DEFAULT_WANDB_DIR))
    os.environ.setdefault("WANDB_CACHE_DIR", str(DEFAULT_WANDB_DIR / "cache"))
    os.environ.setdefault("WANDB_CONFIG_DIR", str(DEFAULT_WANDB_DIR / "config"))
    os.environ["WANDB_PROJECT"] = project
    os.environ["WANDB_MODE"] = mode


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            validate_row(row, path, line_number)
            rows.append(row)
    return rows


def validate_row(row: dict[str, Any], path: Path, line_number: int) -> None:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) not in (2, 3):
        raise ValueError(f"{path}:{line_number} must contain 2 or 3 messages.")
    roles = [message.get("role") for message in messages]
    if roles not in (["system", "user", "assistant"], ["user", "assistant"]):
        raise ValueError(f"{path}:{line_number} has roles {roles}.")


def build_assistant_only_example(row: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    messages = row["messages"]
    prompt_messages = messages[:-1]

    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    if not full_text.startswith(prompt_text):
        raise ValueError("Full chat text does not start with prompt text; cannot build assistant-only labels.")

    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    prompt_len = len(prompt_ids)

    labels = [-100] * len(full_ids)
    labels[prompt_len:] = full_ids[prompt_len:]

    if all(label == -100 for label in labels):
        raise ValueError("Assistant-only labels are empty.")

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def build_full_sequence_example(row: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    text = tokenizer.apply_chat_template(
        row["messages"],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    return {"text": text}


def build_dataset(path: Path, tokenizer: Any, max_length: int, assistant_only_loss: bool) -> Dataset:
    rows = load_jsonl(path)
    formatted = []
    skipped = 0

    for row in rows:
        if assistant_only_loss:
            example = build_assistant_only_example(row, tokenizer)
            token_count = len(example["input_ids"])
        else:
            example = build_full_sequence_example(row, tokenizer)
            token_count = len(tokenizer(example["text"], add_special_tokens=False)["input_ids"])

        if token_count > max_length:
            skipped += 1
            continue
        example["source_id"] = row.get("metadata", {}).get("id")
        example["layer"] = row.get("metadata", {}).get("layer")
        example["feature"] = row.get("metadata", {}).get("feature")
        formatted.append(example)

    if not formatted:
        raise ValueError(f"No usable examples loaded from {path}.")

    loss_mode = "assistant-only" if assistant_only_loss else "full-sequence"
    print(f"Loaded {len(formatted)} examples from {path}; skipped {skipped} over-length examples; loss={loss_mode}.")
    return Dataset.from_list(formatted)


def parse_target_modules(value: str) -> list[str]:
    if value == "default":
        return DEFAULT_TARGET_MODULES
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_torch_dtype(value: str) -> str | torch.dtype:
    if value == "auto":
        return "auto"
    if value == "float32":
        return torch.float32
    if value == "float16":
        return torch.float16
    if value == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported torch dtype: {value}")


def normalize_test_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    normalized = {}
    for key, value in metrics.items():
        if key.startswith("eval_"):
            normalized[f"test_{key.removeprefix('eval_')}"] = value
        else:
            normalized[key] = value
    return normalized


def main() -> int:
    parser = argparse.ArgumentParser(description="LoRA SFT training for DuckDB SQL generation.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--resume-adapter",
        type=Path,
        default=None,
        help="Continue training an existing LoRA adapter instead of creating a fresh one.",
    )
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--validation-file", type=Path, default=DEFAULT_VALIDATION_FILE)
    parser.add_argument("--test-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-name", default="smollm2-duckdb-sql-final")
    parser.add_argument("--wandb-project", default=os.getenv("WANDB_PROJECT", "duckdb-sql-sft"))
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=os.getenv("WANDB_MODE", "online"))
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="default")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument(
        "--torch-dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="auto",
        help="Model load dtype. Use float32 on MPS if backward fails with dtype errors.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate tokenizer and datasets, then exit before loading the model.")
    parser.add_argument("--skip-test-eval", action="store_true", help="Skip final token-level evaluation on the held-out test file.")
    parser.add_argument(
        "--assistant-only-loss",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask labels so loss is computed only on assistant SQL tokens. Use --no-assistant-only-loss to reproduce the old full-sequence setup.",
    )
    args = parser.parse_args()

    configure_wandb(args.wandb_project, args.wandb_mode)

    print(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = build_dataset(args.train_file, tokenizer, args.max_length, args.assistant_only_loss)
    eval_dataset = build_dataset(args.validation_file, tokenizer, args.max_length, args.assistant_only_loss)
    test_dataset = None
    if args.test_file is not None and args.test_file.exists():
        test_dataset = build_dataset(args.test_file, tokenizer, args.max_length, args.assistant_only_loss)

    if args.dry_run:
        print("Dry run completed.")
        print(f"Train examples: {len(train_dataset)}")
        print(f"Validation examples: {len(eval_dataset)}")
        if test_dataset is not None:
            print(f"Test examples: {len(test_dataset)}")
        print("Model loading and training were skipped.")
        return 0

    print(f"Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=parse_torch_dtype(args.torch_dtype),
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )
    model.config.use_cache = False

    if args.resume_adapter:
        print(f"Continuing LoRA adapter: {args.resume_adapter}")
        model = PeftModel.from_pretrained(model, args.resume_adapter, is_trainable=True)
        peft_config = None
    else:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=parse_target_modules(args.target_modules),
        )

    report_to = ["wandb"] if args.wandb_mode != "disabled" else []
    training_args = SFTConfig(
        output_dir=str(args.output_dir),
        run_name=args.run_name,
        report_to=report_to,
        max_length=args.max_length,
        dataset_text_field="text",
        dataset_kwargs={"skip_prepare_dataset": args.assistant_only_loss},
        packing=False,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        gradient_checkpointing=args.gradient_checkpointing,
        bf16=False,
        fp16=False,
        seed=args.seed,
        remove_unused_columns=True,
        dataloader_num_workers=0,
        assistant_only_loss=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving LoRA adapter to {args.output_dir}")
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    print("Running final evaluation...")
    metrics = trainer.evaluate()
    metrics_path = args.output_dir / "eval_metrics.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved eval metrics to {metrics_path}")

    if test_dataset is not None and not args.skip_test_eval:
        print("Running held-out test evaluation...")
        test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")
        test_metrics = normalize_test_metrics(test_metrics)
        trainer.log(test_metrics)
        test_metrics_path = args.output_dir / "test_metrics.json"
        test_metrics_path.write_text(json.dumps(test_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(test_metrics, ensure_ascii=False, indent=2))
        print(f"Saved test metrics to {test_metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
