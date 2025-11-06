# Large Language Model Training and Evaluation Guide

This document provides a comprehensive guide on how to use the provided Python scripts to perform LoRA (Low-Rank Adaptation) fine-tuning, pre-training, and subsequent evaluation of large language models.

## 1. Overview

This project includes a suite of scripts designed for training and evaluating large language models. The primary functionalities are:

*   **LoRA Fine-Tuning**: Supports efficient parameter fine-tuning for various base models, including custom architectures, Qwen, and the Llama series.
*   **Pre-training**: Enables the pre-training of a custom Transformer model from scratch.
*   **Model Evaluation**: Provides both interactive and automated methods to assess the performance of fine-tuned models.
*   **Detailed Monitoring & Logging**: The training scripts are integrated with detailed performance metrics (e.g., loss, perplexity, GPU utilization) and logging capabilities, supporting output to the console, WandB, and local JSON/CSV files.
*   **Distributed Training**: The scripts have built-in support for PyTorch DDP (DistributedDataParallel), allowing for easy multi-GPU training.

## 2. Script Functionality Breakdown

*   `train_lora6.py`, `train_qwen_lora.py`, `train_llama_lora_3b.py`, `train_llama_lora_8b.py`: These are the core LoRA fine-tuning scripts, each tailored for different base models. They load a pre-trained large model and use LoRA to fine-tune it on a specific dataset.
*   `train_pretrain_testing.py`: This script is used for model pre-training. It builds and trains a Transformer model from the ground up based on specified configurations (e.g., layers, dimensions).
*   `eval_model.py`, `eval_qwen_lora.py`, `eval_llama_lora.py`: These are evaluation scripts used to load trained LoRA weights and test the model's performance in an interactive or automated fashion.

## 3. Training Guide

### 3.1 LoRA Fine-Tuning

LoRA is an efficient fine-tuning technique that injects new knowledge into a model by adding low-rank matrices alongside the existing weights, without altering the vast majority of the original model's parameters.

**Common Parameter Descriptions:**

*   `--epochs <integer>`: The total number of training epochs.
*   `--batch_size <integer>`: The number of samples in each training batch.
*   `--learning_rate <float>`: The step size for model weight updates.
*   `--lora_rank <integer>`: The rank of the LoRA matrices. This is a core hyperparameter; a higher rank means more trainable parameters and stronger fitting capability, but also increased computational cost. Common values are 4, 8, 16, 64, etc.
*   `--lora_name <string>`: A unique name for the LoRA weights from this training run, used for saving model files.
*   `--data_path <path>`: The path to the training dataset file (typically in `.jsonl` format).
*   `--eval_samples <integer>`: The number of samples to use for evaluating model performance at the end of each epoch.

**Training Examples:**

1.  **Train a custom model (`train_lora6.py`)**

    ```bash
    python train_lora6.py \
        --lora_rank 512 \
        --lora_alpha 1024 \
        --lora_name "med_lora6_512_1024_1_60_12" \
        --batch_size 12 \
        --epochs 60 \
        --eval_samples 100 \
        --data_path "./dataset/medqa_conversations.jsonl"
    ```
    *   `--lora_alpha`: The scaling factor for LoRA, often set to twice the `lora_rank`.

2.  **Train a Qwen model (`train_qwen_lora.py`)**

    ```bash
    python train_qwen_lora.py \
      --epochs 60 \
      --batch_size 4 \
      --learning_rate 5e-5 \
      --lora_rank 598 \
      --lora_scale 2.0 \
      --eval_samples 100 \
      --data_path ./dataset/lora_data2_deduplicated.jsonl \
      --lora_name "qwen2_lora_experiment_1"
    ```
    *   `--lora_scale`: Similar to `lora_alpha`, this parameter adjusts the intensity of the LoRA adaptation.

3.  **Train a Llama 3.2 1B model**

    ```bash
    # (Assuming train_llama_lora.py is the script for this command)
    python train_llama_lora.py \
      --epochs 60 \
      --batch_size 2 \
      --learning_rate 5e-5 \
      --lora_rank 1365 \
      --lora_scale 2.0 \
      --eval_samples 100 \
      --data_path ./dataset/lora_data2_deduplicated.jsonl \
      --lora_name "llama32_lora_experiment_1"
    ```

4.  **Train Llama 3B/8B Models**

    ```bash
    # Train 3B model
    python train_llama_lora_3b.py \
      --lora_rank 16 \
      --lora_scale 32.0 \
      --max_seq_len 512 \
      --lora_name "llama3_3b_lora_16_32" \
      --epochs 60 \
      --eval_samples 100 \
      --data_path ./dataset/lora_data2_deduplicated.jsonl \
      --batch_size 1 \
      --learning_rate 5e-5

    # Train 8B model
    python train_llama_lora_8b.py \
      --lora_rank 4 \
      --lora_scale 8.0 \
      --max_seq_len 128 \
      --lora_name "llama3_8b_lora_8_16" \
      --epochs 60 \
      --data_path ./dataset/lora_data2_deduplicated.jsonl \
      --batch_size 1 \
      --learning_rate 5e-5
    ```
    *   `--max_seq_len`: The maximum sequence length the model can process. A smaller value reduces VRAM usage.

### 3.2 Key Training Features
From analyzing the source code of `train_qwen_lora.py` and `train_llama_lora.py`, we can identify several key features:

*   **Checkpointing**:
    *   The **latest** LoRA weights are automatically saved during training to `out/lora/latest_<lora_name>.pth`.
    *   After each epoch, an evaluation is performed. If the current model's F1 score is better than the previous best, the **best** model is saved to `out/lora/best_<lora_name>.pth`.
*   **Logging & Metrics**:
    *   Detailed step-by-step metrics (e.g., loss, lr, grad_norm, throughput, peak_memory) are recorded in the `out/metrics/<lora_name>_steps.jsonl` file.
    *   Epoch summary information and evaluation results (e.g., Exact Match, F1 Score, ROUGE-L, BLEU) are logged to the `out/metrics/<lora_name>_summary.jsonl` file.
*   **Resume Training**:
    *   By adding the `--resume` flag when launching a script, it will attempt to load weights from `out/lora/latest_<lora_name>.pth` and continue training from where it left off.

## 4. Evaluation Guide

After training is complete, use the evaluation scripts to interact with or test your fine-tuned model.

**Common Parameter Descriptions:**

*   `--lora_path <path>`: Path to the trained LoRA weights file (`.pth` format). This is typically the `best_` or `latest_` checkpoint.
*   `--lora_rank` / `--lora_r <integer>`: **Must** be the same value as the `lora_rank` used during training.
*   `--lora_scale <float>`: **Must** match the `lora_scale` or `lora_alpha` used during training.
*   `--temperature <float>`: Controls the randomness of the generated text. A lower value makes the output more deterministic and conservative; a higher value makes it more creative and diverse. A value of `0` or near-zero (e.g., `0.001`) will produce nearly identical outputs for the same input.

**Evaluation Examples:**

1.  **Evaluate a custom model (`eval_model.py`)**

    ```bash
    python eval_model.py \
        --lora_path "out/lora/lora8_256_512_f_768.pth" \
        --lora_r 256 \
        --lora_scale 2 \
        --temperature 0
    ```

2.  **Evaluate a Qwen model in interactive mode (`eval_qwen_lora.py`)**

    ```bash
    python eval_qwen_lora.py \
      --lora_path "out/lora/latest_qwen2_lora_experiment_1.pth" \
      --lora_rank 598 \
      --lora_scale 1.0 \
      --mode interactive \
      --temperature 0.001
    ```
    *   `--mode interactive`: Starts a command-line interface that allows you to chat directly with the model and get real-time responses.

3.  **Evaluate a Llama model in interactive mode (`eval_llama_lora.py`)**

    ```bash
    python eval_llama_lora.py \
      --lora_path "out/lora/best_llama32_lora_experiment_1.pth" \
      --lora_rank 1365 \
      --lora_scale 1.0 \
      --mode interactive \
      --temperature 0.001
    ```

## 5. Directory Structure

The project will automatically generate and use the following directory structure during runtime:

```
.
├── dataset/                  # Contains dataset files
│   ├── medqa_conversations.jsonl
│   └── lora_data2_deduplicated.jsonl
├── out/                      # Root directory for all outputs
│   ├── lora/                 # Stores trained LoRA weights
│   │   ├── best_...
│   │   └── latest_...
│   └── metrics/              # Stores training logs and metrics
│       ├── ..._steps.jsonl
│       └── ..._summary.jsonl
├── model/                    # Contains model code and tokenizers
│   └── ...
└── train_*.py                # Training scripts
└── eval_*.py                 # Evaluation scripts
```