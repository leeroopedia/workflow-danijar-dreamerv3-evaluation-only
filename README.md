# DreamerV3 Evaluation Only

> Evaluate a pretrained DreamerV3 reinforcement learning agent on any supported environment — no training required.

## Overview

### What is this?

This workflow loads a pretrained DreamerV3 checkpoint and runs the agent's learned policy in an environment to measure its performance. DreamerV3 is a model-based reinforcement learning agent that learns to play games and control robots by building an internal world model. This tool lets you see how well a trained agent performs without modifying it.

### Why use this?

After training a DreamerV3 agent (which can take days on GPU), you need a clean way to measure its performance separately from training. Evaluation-only mode runs the policy without any training overhead — no replay buffer, no gradient updates, no world model learning. This gives unbiased benchmark scores and lets you test the same checkpoint across different scenarios.

### When to use this?

Use this workflow when you have a trained DreamerV3 checkpoint and want to:

- **Generate benchmark scores** after training completes
- **Compare multiple checkpoints** from different training runs or stages
- **Test generalization** by running a model on environment variants
- **Record agent behavior** for visualization or analysis
- **Validate reproducibility** of reported scores

**Example use cases:**
- Evaluate an Atari Pong agent and record its score over 100 episodes
- Test a DMC Walker checkpoint on different terrain configurations
- Compare early vs. late training checkpoints on Crafter
- Generate TensorBoard logs of evaluation metrics for a paper

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended) or CPU
- A pretrained DreamerV3 checkpoint file
- The environment suite matching your checkpoint (e.g., `ale-py` for Atari)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-danijar-dreamerv3-evaluation-only.git
cd workflow-danijar-dreamerv3-evaluation-only
pip install -r requirements.txt
```

### Basic Usage

```bash
# Evaluate on Atari Pong
python scripts/evaluate.py \
    --configs atari \
    --task atari_pong \
    --from_checkpoint /path/to/checkpoint

# Evaluate on DMC Walker Walk
python scripts/evaluate.py \
    --configs dmc_vision \
    --task dmc_walker_walk \
    --from_checkpoint /path/to/checkpoint
```

---

## Project Structure

```
workflow-danijar-dreamerv3-evaluation-only/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default evaluation parameters
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── loader.py             # Config loading and CLI parsing
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── builder.py            # Agent architecture construction
│   │   └── checkpoint.py         # Checkpoint loading
│   ├── environment/
│   │   ├── __init__.py
│   │   └── factory.py            # Environment creation and wrapping
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── runner.py             # Evaluation loop and episode collection
│   └── logging/
│       ├── __init__.py
│       └── logger_factory.py     # Logger output configuration
└── scripts/
    ├── evaluate.py               # Main entry point (modular)
    └── evaluate_quick.py         # Minimal entry point (direct DreamerV3 call)
```

**Why this structure?** The evaluation pipeline has five distinct stages (config, agent, environment, eval loop, logging) that map naturally to separate modules. This separation makes it straightforward to swap individual components — for example, using a custom logger or modifying the episode collection logic — without touching the rest of the pipeline.

---

## Configuration

Configuration is loaded from the DreamerV3 package's `configs.yaml` and can be overridden via CLI flags. The `config/default.yaml` in this repository documents all available parameters.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--from_checkpoint` | Path to pretrained checkpoint file | (required) |
| `--task` | Environment in `suite_name` format | `dummy_disc` |
| `--configs` | Named config presets to apply | `defaults` |
| `--run.envs` | Number of parallel eval environments | `16` |
| `--run.steps` | Total environment steps to evaluate | `1e10` |
| `--run.log_every` | Seconds between metric writes | `120` |
| `--run.debug` | Run single-threaded for debugging | `True` |
| `--logger.outputs` | Output backends list | `[jsonl, scope]` |
| `--jax.platform` | Device: `cuda`, `cpu`, or `tpu` | `cuda` |

### Environment Presets

Apply a preset to configure environment-specific settings automatically:

| Preset | Suite | Notes |
|--------|-------|-------|
| `atari` | Atari (ALE) | 96x96, grayscale, 4x frame repeat |
| `atari100k` | Atari 100K | 64x64, color, 4x frame repeat |
| `dmc_vision` | DMC from pixels | 64x64, proprioception + image |
| `crafter` | Crafter | 64x64 |

---

## Detailed Usage

### Step-by-Step Guide

**1. Obtain a checkpoint.** Train a DreamerV3 agent or download a pretrained one. The checkpoint is typically at `<logdir>/ckpt/` from a training run.

**2. Match the config to training.** The environment config and agent architecture must be identical to what was used during training. Apply the same named presets:

```bash
# If the agent was trained with: --configs atari large
# Then evaluate with the same presets:
python scripts/evaluate.py --configs atari large \
    --task atari_breakout \
    --from_checkpoint ~/logdir/20240101T120000/ckpt
```

**3. Run evaluation.**

```bash
python scripts/evaluate.py \
    --configs atari \
    --task atari_pong \
    --from_checkpoint /path/to/checkpoint \
    --run.envs 4 \
    --run.steps 500000
```

**4. Inspect results.** Evaluation metrics are written to `<logdir>/metrics.jsonl` and `<logdir>/scores.jsonl`. If TensorBoard is enabled, view with:

```bash
tensorboard --logdir ~/logdir/
```

### Advanced Options

**CPU-only evaluation:**
```bash
python scripts/evaluate.py --configs atari \
    --task atari_pong \
    --from_checkpoint /path/to/ckpt \
    --jax.platform cpu
```

**Debug mode (single environment, no parallelism):**
```bash
python scripts/evaluate.py --configs atari \
    --task atari_pong \
    --from_checkpoint /path/to/ckpt \
    --run.debug True --run.envs 1
```

**Log to TensorBoard and WandB:**
```bash
python scripts/evaluate.py --configs atari \
    --task atari_pong \
    --from_checkpoint /path/to/ckpt \
    --logger.outputs [jsonl,tensorboard,wandb]
```

**Quick evaluation using DreamerV3 directly (no modular src/):**
```bash
python scripts/evaluate_quick.py \
    --configs atari \
    --task atari_pong \
    --from_checkpoint /path/to/ckpt \
    --script eval_only
```

---

## References

- [DreamerV3 Repository](https://github.com/danijar/dreamerv3) — Original implementation by Danijar Hafner
- [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104) — DreamerV3 paper (Hafner et al., 2023)
- [DreamerV3 Project Page](https://danijar.com/dreamerv3) — Overview and results

---

## License

This workflow follows the license of the original [DreamerV3 repository](https://github.com/danijar/dreamerv3).
