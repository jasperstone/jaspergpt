"""Fine-tune a GPT-style causal language model on the EmpatheticDialogues dataset.

This script uses TensorFlow-backed Hugging Face models so it can leverage Intel GPUs
through intel-extension-for-tensorflow when available.
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List

import tensorflow as tf
from datasets import Dataset, DownloadMode, load_dataset
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    TFAutoModelForCausalLM,
)

# Default configuration keeps resource usage modest while still performing a real fine-tune.
DEFAULT_MODEL = "distilgpt2"
DEFAULT_OUTPUT_DIR = "models/empathetic-gpt2"

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL,
        help="Pretrained causal LM checkpoint to start from (Hugging Face hub id or local path).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the fine-tuned weights, tokenizer, and training logs will be stored.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Global batch size. Increase cautiously; Intel Arc GPUs typically handle 4-8 for distilgpt2.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of passes over the dataset. Start with 1 to validate the pipeline.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=5e-5,
        help="Adam learning rate for fine-tuning.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=10_000,
        help=(
            "Limit the number of EmpatheticDialogues training samples. "
            "Set to None or a negative value to use the full split."
        ),
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Maximum token length per training example (longer samples are truncated).",
    )
    parser.add_argument(
        "--shuffle-buffer",
        type=int,
        default=2048,
        help="Buffer size for dataset shuffling before batching.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=str,
        default="data/hf_cache",
        help="Cache directory for Hugging Face datasets (isolates downloads from global cache).",
    )
    parser.add_argument(
        "--hf-modules-dir",
        type=str,
        default="data/hf_modules",
        help="Directory for cached Hugging Face dataset modules.",
    )
    parser.add_argument(
        "--log-steps",
        type=int,
        default=50,
        help="How frequently to log training progress (in optimizer steps).",
    )
    parser.add_argument(
        "--mixed-precision",
        type=str,
        default="none",
        choices=("none", "mixed_bfloat16", "mixed_float16"),
        help=(
            "Set a Keras mixed precision policy. mixed_bfloat16 is recommended for Intel XPUs "
            "to shrink activation memory."
        ),
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    )


def ensure_output_dir(path: str) -> Path:
    output_path = Path(path)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def maybe_configure_mixed_precision(policy: str) -> None:
    if policy == "none":
        return

    try:
        from tensorflow.keras import mixed_precision

        mixed_precision.set_global_policy(policy)
        logger.info("Enabled mixed precision policy: %s", policy)
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("Could not enable mixed precision (%s): %s", policy, exc)


def _enable_memory_growth(devices) -> None:
    for device in devices:
        try:
            tf.config.experimental.set_memory_growth(device, True)
            logger.info("Enabled memory growth for %s", device.name)
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Could not enable memory growth on %s: %s", device.name, exc)


def report_devices() -> None:
    xpus = tf.config.list_physical_devices("XPU")
    gpus = tf.config.list_physical_devices("GPU")

    if xpus:
        logger.info("Detected TensorFlow XPUs: %s", xpus)
        _enable_memory_growth(xpus)
    if gpus:
        logger.info("Detected TensorFlow GPUs: %s", gpus)
        _enable_memory_growth(gpus)

    if not xpus and not gpus:
        logger.warning(
            "No GPU/XPU detected by TensorFlow. Training will fall back to CPU, which is significantly slower."
        )


def load_and_prepare_dataset(max_samples: int | None, cache_dir: Path, modules_dir: Path) -> Dataset:
    logger.info(
        "Loading EmpatheticDialogues dataset from Hugging Face hub (cache=%s, modules=%s)…",
        cache_dir,
        modules_dir,
    )
    try:
        raw_dataset = load_dataset(
            "facebook/empathetic_dialogues",
            split="train",
            cache_dir=str(cache_dir),
            trust_remote_code=True,
        )
    except UnicodeDecodeError:
        logger.warning(
            "Cached EmpatheticDialogues metadata could not be decoded. Purging %s and forcing re-download.",
            cache_dir,
        )
        shutil.rmtree(cache_dir, ignore_errors=True)
        shutil.rmtree(modules_dir, ignore_errors=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        modules_dir.mkdir(parents=True, exist_ok=True)
        raw_dataset = load_dataset(
            "facebook/empathetic_dialogues",
            split="train",
            cache_dir=str(cache_dir),
            download_mode=DownloadMode.FORCE_REDOWNLOAD,
            trust_remote_code=True,
        )

    if max_samples and max_samples > 0:
        logger.info("Selecting the first %d samples to keep runtime manageable.", max_samples)
        raw_dataset = raw_dataset.select(range(min(max_samples, len(raw_dataset))))

    return raw_dataset


def build_text(example: Dict[str, str]) -> str:
    """Shape a single training example into a prompt/response string."""
    prompt = example.get("prompt", "").strip()
    context = example.get("context", "").strip()
    utterance = example.get("utterance", "").strip()
    speaker = example.get("speaker", "Speaker").strip() or "Speaker"

    prompt_parts: List[str] = []
    if prompt:
        prompt_parts.append(f"Situation: {prompt}")
    if context:
        prompt_parts.append(f"Context: {context}")
    if utterance:
        prompt_parts.append(f"{speaker}: {utterance}")
    return "\n".join(prompt_parts)


def tokenize_dataset(dataset: Dataset, tokenizer, max_length: int) -> Dataset:
    logger.info("Tokenizing %d samples…", len(dataset))

    def tokenize_batch(batch: Dict[str, List[str]]) -> Dict[str, List[List[int]]]:
        batch_size = len(batch["utterance"])
        texts = []
        for idx in range(batch_size):
            example = {key: batch[key][idx] for key in batch}
            texts.append(build_text(example))
        return tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )
    return tokenized


def create_tf_dataset(tokenized: Dataset, data_collator, batch_size: int, shuffle_buffer: int):
    base_dataset = tokenized.to_tf_dataset(
        columns=["input_ids", "attention_mask", "labels"],
        shuffle=False,
        batch_size=batch_size,
        collate_fn=data_collator,
    )

    def split_features_labels(features):
        labels = features["labels"]
        feature_dict = {
            "input_ids": features["input_ids"],
            "attention_mask": features.get("attention_mask"),
        }
        return feature_dict, labels

    tf_dataset = base_dataset.map(split_features_labels)

    options = tf.data.Options()
    options.experimental_deterministic = False
    tf_dataset = tf_dataset.with_options(options)
    tf_dataset = tf_dataset.shuffle(shuffle_buffer, reshuffle_each_iteration=True)
    return tf_dataset


def main() -> None:
    args = parse_args()
    configure_logging()
    maybe_configure_mixed_precision(args.mixed_precision)
    tf.random.set_seed(args.seed)

    report_devices()

    output_dir = ensure_output_dir(args.output_dir)
    hf_cache_dir = ensure_output_dir(args.hf_cache_dir)
    hf_modules_dir = ensure_output_dir(args.hf_modules_dir)
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_cache_dir))
    os.environ.setdefault("HF_MODULES_CACHE", str(hf_modules_dir))
    logger.info("Saving checkpoints and tokenizer to %s", output_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        logger.info("Setting pad_token to eos_token for causal LM training.")
        tokenizer.pad_token = tokenizer.eos_token

    model = TFAutoModelForCausalLM.from_pretrained(args.model_name)
    model.config.pad_token_id = tokenizer.pad_token_id

    raw_dataset = load_and_prepare_dataset(args.max_samples, hf_cache_dir, hf_modules_dir)
    tokenized_dataset = tokenize_dataset(raw_dataset, tokenizer, args.max_length)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        return_tensors="tf",
    )

    tf_train_dataset = create_tf_dataset(
        tokenized=tokenized_dataset,
        data_collator=data_collator,
        batch_size=args.batch_size,
        shuffle_buffer=args.shuffle_buffer,
    )

    num_samples = len(tokenized_dataset)
    steps_per_epoch = max(num_samples // args.batch_size, 1)
    logger.info(
        "Training for %d epoch(s) • %d samples • batch size %d • %d steps/epoch",
        args.epochs,
        num_samples,
        args.batch_size,
        steps_per_epoch,
    )

    model.compile(optimizer="adam")
    try:
        model.optimizer.learning_rate.assign(args.learning_rate)
    except AttributeError:
        model.optimizer.lr.assign(args.learning_rate)

    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    callbacks: List[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_dir / "weights.{epoch:02d}"),
            save_weights_only=True,
            save_best_only=False,
        ),
        tf.keras.callbacks.TensorBoard(log_dir=str(output_dir / "logs"), update_freq=args.log_steps),
    ]

    model.fit(
        tf_train_dataset,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
    )

    logger.info("Training complete. Saving model and tokenizer…")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Artifacts saved to %s", output_dir)


if __name__ == "__main__":
    main()
