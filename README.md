# jaspergpt

Fine-tuning and chatting with a lightweight GPT-style language model using
TensorFlow on Intel GPUs inside a VS Code dev container.

## Prerequisites

- Windows 11 with WSL2 enabled and the **Intel Graphics Driver for WSL** installed.
- Python 3.10 inside WSL. On Ubuntu 24.04, install it via the deadsnakes PPA:

	```bash
	sudo apt update
	sudo apt install -y software-properties-common
	sudo add-apt-repository -y ppa:deadsnakes/ppa
	sudo apt update
	sudo apt install -y python3.10 python3.10-venv python3.10-distutils
	curl -sS https://bootstrap.pypa.io/get-pip.py | sudo python3.10
	```
- Docker Desktop (or Docker Engine) accessible from WSL.
- VS Code with the *Dev Containers* extension.

To confirm WSL can see your GPU:

```bash
ls /dev/dxg   # should exist
clinfo | grep -E "Device Name|Driver version"
```

## Getting Started (WSL native)

1. Create and activate a Python 3.10 virtual environment inside WSL:

	```bash
	rm -rf .venv  # if an older venv exists
	python3.10 -m venv .venv
	source .venv/bin/activate
	curl -sS https://bootstrap.pypa.io/get-pip.py | python
	pip install --upgrade pip
	```

2. Install dependencies (pulled from `requirements.txt`):

	```bash
	pip install -r requirements.txt
	```

3. Load the Intel GPU runtime environment (adds oneAPI libraries to your path):

	```bash
	source scripts/itex-env.sh
	```

4. Confirm TensorFlow can see the Intel GPU passthrough:

	```bash
	python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
	```

	An entry containing `type='XPU'` or `type='GPU'` indicates success. If you only
	see CPU, revisit the WSL GPU driver install and ensure `/dev/dxg` exists.

## Training

Run the training script to fine-tune a GPT-style model on the
[EmpatheticDialogues](https://huggingface.co/datasets/facebook/empathetic_dialogues) dataset.

```bash
	source scripts/itex-env.sh
	python src/train.py \
	--model-name sshleifer/tiny-gpt2 \
	--batch-size 1 \
	--epochs 2 \
	--max-length 96 \
	--shuffle-buffer 256 \
	--mixed-precision mixed_bfloat16 \
	--max-samples 6000 \
	--output-dir models/empathetic-gpt2-tiny-6k
```

This run finishes on an Intel Arc GPU in about 30 minutes (mixed-precision enabled).
Adjust `--max-samples` or `--epochs` if you need shorter or longer training,
and monitor TensorBoard logs under the chosen output directory for loss trends.

## Inference

After training, launch the CLI chat loop (run from the project root inside the
virtual environment):

```bash
	source scripts/itex-env.sh
	python src/chat.py --model-path models/empathetic-gpt2-tiny-6k
```

Type your prompts, then exit with `quit` or `exit`. Use `--temperature`,
`--top-k`, and `--max-new-tokens` to tweak sampling behaviour.

## Notes

- The default configuration limits training to 10k samples so the workflow runs
	quickly. Remove `--max-samples` (or set a higher value) for a fuller fine-tune.
- TensorBoard logs are written to `models/empathetic-gpt2/logs`; launch
	TensorBoard with `tensorboard --logdir models/empathetic-gpt2/logs` inside
	the virtual environment if you'd like live metrics.
- If you hit a UTF-8 decoding error while loading the dataset, clear the Hugging
	Face cache with

	```bash
	rm -rf ~/.cache/huggingface/datasets/facebook___empathetic_dialogues
	rm -rf ~/.cache/huggingface/modules/datasets_modules/datasets/facebook--empathetic_dialogues
	```
	The training script now stores future downloads under `data/hf_cache/` and
	dataset modules under `data/hf_modules/`.
- If TensorFlow falls back to CPU, revisit your WSL GPU driver installation and
	ensure Docker Desktop has GPU support enabled.
