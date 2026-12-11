"""LoRA SFT training pipeline using TRL + PEFT.

Trains a LoRA adapter on SmolLM2-135M-Instruct for tool calling, with:
- Assistant-only loss masking (via TRL's DataCollatorForCompletionOnlyLM)
- PEFT LoRA configuration
- Deterministic seeding
- Run metadata and metrics written to results/
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer  # type: ignore[attr-defined]

from ml.core.config import ForgeConfig
from ml.core.run_metadata import RunTimer, create_run_metadata
from ml.core.seeding import seed_everything
from ml.datasets.generator import compute_dataset_hash, generate_dataset
from ml.datasets.models import TrainingExample
from ml.training.formatter import examples_to_dataset


def create_lora_config(config: ForgeConfig) -> LoraConfig:
    """Create PEFT LoRA configuration from ForgeConfig."""
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.training.lora_rank,
        lora_alpha=config.training.lora_alpha,
        lora_dropout=config.training.lora_dropout,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
    )


def load_model_and_tokenizer(
    config: ForgeConfig,
) -> tuple[Any, Any]:
    """Load base model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.name,
        revision=config.model.revision,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model.name,
        revision=config.model.revision,
        torch_dtype=torch.float32,
        trust_remote_code=False,
    )
    model.config.use_cache = False  # required for gradient checkpointing
    return model, tokenizer


def prepare_dataset(
    examples: list[TrainingExample],
    tokenizer: Any,
) -> Dataset:
    """Convert training examples to a HuggingFace Dataset."""
    formatted = examples_to_dataset(examples)

    # Apply chat template to each example
    def apply_template(example: dict[str, Any]) -> dict[str, str]:
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": str(text)}

    dataset = Dataset.from_list(formatted)
    dataset = dataset.map(apply_template)
    return dataset


def train_lora(
    config: ForgeConfig,
    output_dir: Path | None = None,
    max_steps: int | None = None,
    train_data: list[Any] | None = None,
    eval_data: list[Any] | None = None,
    adapter_path: str | None = None,
) -> dict[str, Any]:
    """Run LoRA SFT training.

    If train_data/eval_data are provided (as lists of TrainingExample),
    they override the default augmented dataset.

    If adapter_path is provided, continues training from that adapter
    (recovery scenario). Otherwise creates a fresh LoRA adapter.

    Returns a dict with training results and metrics.
    """
    seed_everything(config.seed)
    output_dir = output_dir or Path("outputs/lora_sft")
    output_dir.mkdir(parents=True, exist_ok=True)
    steps = max_steps or config.training.max_steps

    # Load model
    model, tokenizer = load_model_and_tokenizer(config)

    # Apply LoRA — either fresh or continued from existing adapter
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
        starting_point = adapter_path
        print(f"Continuing training from adapter: {adapter_path}")
    else:
        lora_config = create_lora_config(config)
        model = get_peft_model(model, lora_config)
        starting_point = "base_model"
        print("Training fresh LoRA adapter from base model")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    # Prepare data
    if train_data is not None and eval_data is not None:
        train_examples = train_data
        eval_examples = eval_data
    else:
        from ml.datasets.augmentor import generate_augmented_dataset
        from ml.datasets.dedup import dedup_examples

        train_raw, eval_raw, _v2_eval = generate_augmented_dataset(seed=config.seed.global_seed)
        train_examples, _ = dedup_examples(train_raw)
        eval_examples, _ = dedup_examples(eval_raw)

    seed_dataset = generate_dataset(seed=config.seed.global_seed)
    dataset_hash = compute_dataset_hash(seed_dataset)

    train_dataset = prepare_dataset(train_examples, tokenizer)
    eval_dataset = prepare_dataset(eval_examples, tokenizer)

    # Compute epochs
    effective_batch = config.training.batch_size * config.training.gradient_accumulation_steps
    steps_per_epoch = max(1, len(train_examples) // effective_batch)
    actual_epochs = (steps or config.training.max_steps) / steps_per_epoch
    print(
        f"Training: {len(train_examples)} examples, {steps_per_epoch} steps/epoch, "
        f"{steps} steps = {actual_epochs:.1f} epochs"
    )

    # Training config — completion_only_loss masks everything except the
    # assistant turn so the model only learns to generate tool calls.
    training_args = SFTConfig(
        output_dir=str(output_dir),
        max_steps=steps,
        per_device_train_batch_size=config.training.batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        warmup_steps=config.training.warmup_steps,
        max_length=config.training.max_seq_length,
        logging_steps=10,
        save_steps=max(steps // 2, 1),
        eval_strategy="steps",
        eval_steps=max(steps // 4, 1),
        seed=config.seed.global_seed,
        bf16=False,
        fp16=False,
        dataloader_pin_memory=False,
        report_to="none",
        dataset_text_field="text",
        completion_only_loss=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    # Train
    train_result = trainer.train()

    # Save adapter
    adapter_dir = output_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Collect metrics
    metrics = {
        "train_loss": train_result.training_loss,
        "train_steps": train_result.global_step,
        "epochs": round(actual_epochs, 2),
        "steps_per_epoch": steps_per_epoch,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 2),
        "dataset_size": len(train_examples),
        "eval_size": len(eval_examples),
        "dataset_hash": dataset_hash,
        "adapter_dir": str(adapter_dir),
        "starting_point": starting_point,
        "model_name": config.model.name,
    }

    # Eval metrics
    eval_result = trainer.evaluate()
    metrics["eval_loss"] = eval_result.get("eval_loss")

    return metrics


def run_training(config_path: Path | None = None) -> None:
    """Entry point for training. Writes results to results/."""
    config = ForgeConfig.from_yaml(config_path) if config_path else ForgeConfig()

    run_id = f"sft_lora_{config.config_hash()}"
    dataset = generate_dataset(seed=config.seed.global_seed)
    dataset_hash = compute_dataset_hash(dataset)
    meta = create_run_metadata(run_id, config, dataset_hash=dataset_hash)

    with RunTimer(meta, output_dir=Path("results")):
        print(f"Starting LoRA SFT training (run: {run_id})")
        metrics = train_lora(config)
        meta.metrics = metrics
        print(f"Training complete. Loss: {metrics['train_loss']:.4f}")
        print(f"Eval loss: {metrics.get('eval_loss', 'N/A')}")

    print(f"Results written to results/{run_id}.json")


if __name__ == "__main__":
    run_training()
