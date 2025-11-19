"""CLI chat loop for interacting with a fine-tuned causal language model.

This module provides a small interactive loop for running autoregressive
generation with a fine-tuned GPT-style model saved by `train.py`.

Important ML/AI notes included here:

- Causal generation semantics: GPT-style models are trained to predict the next
    token given previous tokens. During inference we build a single prompt that
    contains conversation turns and ask the model to continue with the assistant
    reply. The tokenizer's `eos_token` is used as `pad_token` for causal models
    when no explicit pad token exists — this avoids unexpected token ids in
    padded batches and keeps generation endpoints well-defined.
- Decoding choices: `temperature` controls randomness (temperature=0 -> greedy),
    `top_k` restricts sampling to the top-K logits at each step. We enable
    sampling (`do_sample`) when `temperature > 0` so deterministic runs remain
    reproducible.
- Prompt formatting and history: We keep a small number of prior turns in the
    prompt to provide context while bounding prompt length to avoid large memory
    / compute during generation.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List

import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModelForCausalLM

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/empathetic-gpt2",
        help="Path to the fine-tuned model directory (as produced by train.py).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature; lower values make responses more deterministic.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k sampling cut-off. Set to 0 to disable.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=120,
        help="Maximum tokens to generate for each assistant reply.",
    )
    parser.add_argument(
        "--history-turns",
        type=int,
        default=6,
        help="How many previous user/assistant turns to keep in the prompt context.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def load_model(model_path: str):
    model_dir = Path(model_path)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model path '{model_dir}' does not exist. Run train.py first.")

    logger.info("Loading model from %s", model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = TFAutoModelForCausalLM.from_pretrained(model_dir)
    model.config.pad_token_id = tokenizer.pad_token_id

    devices = tf.config.list_physical_devices("GPU")
    logger.info("TensorFlow devices: %s", devices or "<none>")
    return tokenizer, model


def build_prompt(history: List[str], user_input: str, max_turns: int) -> str:
    history = history[-max_turns:]
    prompt_lines = history + [f"User: {user_input}", "Assistant:"]
    return "\n".join(prompt_lines)


def extract_reply(full_text: str) -> str:
    if "Assistant:" not in full_text:
        return full_text.strip()
    segments = full_text.split("Assistant:")
    reply = segments[-1]
    # Remove any trailing annotation from subsequent turns.
    for marker in ("User:", "assistant:", "user:"):
        if marker in reply:
            reply = reply.split(marker)[0]
    return reply.strip()


def chat_loop(tokenizer, model, temperature: float, top_k: int, max_new_tokens: int, history_turns: int) -> None:
    history: List[str] = []
    print("Type 'quit' or 'exit' to stop.")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()  # newline for clean exit
            break

        if user_input.lower() in {"quit", "exit"}:
            break
        if not user_input:
            continue

        prompt = build_prompt(history, user_input, history_turns)
        inputs = tokenizer(prompt, return_tensors="tf")
        generation_kwargs = dict(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        if top_k > 0:
            generation_kwargs["top_k"] = top_k

        output_ids = model.generate(**inputs, **generation_kwargs)
        generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        reply = extract_reply(generated)
        print(f"Assistant: {reply}")

        history.extend([f"User: {user_input}", f"Assistant: {reply}"])


def main() -> None:
    args = parse_args()
    configure_logging()
    tokenizer, model = load_model(args.model_path)
    chat_loop(
        tokenizer=tokenizer,
        model=model,
        temperature=args.temperature,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        history_turns=args.history_turns,
    )


if __name__ == "__main__":
    main()
