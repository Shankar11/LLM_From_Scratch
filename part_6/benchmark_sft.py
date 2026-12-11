
"""
benchmark_sft.py

Compare supervised fine-tuned GPT checkpoints.

Metrics:
- Teacher-forced cross-entropy loss
- Perplexity
- Supervised token accuracy
- Exact response match
- EOS termination rate
- Generation latency
- Generated tokens per second

Outputs:
- CSV reports
- JSON reports
- Matplotlib comparison charts

Run from part_6:
    python benchmark_sft.py
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time

from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent

sys.path.append(str(ROOT.parent / "part_3"))

from model_modern import GPTModern
from collator_sft import SFTCollator
from formatters import format_prompt_only
from datasets import load_dataset


# --------------------------------------------------
# Custom evaluation prompts
# --------------------------------------------------

CUSTOM_PROMPTS = [
    "What does DNA stand for?",
    "What are the three primary colors?",
    "What is the capital of France?",
    "Expand the abbreviation DNA.",
    "What is the capital of India?",
    "What is 15 multiplied by 4?",
    "Write a Python function to calculate factorial.",
    "List three benefits of exercise."
]


# --------------------------------------------------
# Load evaluation dataset
# --------------------------------------------------

def load_eval_dataset(split):

    print(f"Loading evaluation split: {split}")

    ds = load_dataset(
        "tatsu-lab/alpaca",
        split=split
    )

    items = []

    for row in ds:

        prompt = row["instruction"]

        extra_input = row.get("input", "").strip()

        if extra_input:
            prompt += "\n" + extra_input

        response = row["output"]

        items.append((prompt, response))

    return items


# --------------------------------------------------
# Discover available checkpoints
# --------------------------------------------------

def discover_checkpoints(runs_dir):

    checkpoints = sorted(
        runs_dir.glob("*/model_last.pt")
    )

    if not checkpoints:
        raise RuntimeError(
            f"No checkpoints found in {runs_dir}"
        )

    return checkpoints


# --------------------------------------------------
# Load model and tokenizer
# --------------------------------------------------

def load_model(checkpoint, device, bpe_dir):

    ckpt = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    cfg = ckpt["config"]

    col = SFTCollator(
        block_size=cfg["block_size"],
        bpe_dir=str(bpe_dir)
    )

    model = GPTModern(
        vocab_size=cfg["vocab_size"],
        block_size=cfg["block_size"],
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        n_embd=cfg["n_embd"],
        dropout=cfg.get("dropout", 0.0),
        use_rmsnorm=cfg.get("use_rmsnorm", True),
        use_swiglu=cfg.get("use_swiglu", True),
        rope=cfg.get("rope", True),
        max_pos=cfg.get("max_pos", 4096),
        sliding_window=cfg.get("sliding_window"),
        attention_sink=cfg.get("attention_sink", 0),
        n_kv_head=cfg.get("n_kv_head")
    )

    model.load_state_dict(ckpt["model"])

    model = model.to(device)
    model.eval()

    return model, col, cfg


# --------------------------------------------------
# Synchronize CUDA for accurate timing
# --------------------------------------------------

def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)


# --------------------------------------------------
# Generate a response
# --------------------------------------------------

@torch.inference_mode()
def generate_response(
    model,
    col,
    prompt,
    device,
    max_new_tokens=128
):

    prompt_text = format_prompt_only(
        prompt
    ).replace("</s>", "")

    prompt_ids = col.encode(prompt_text)

    remaining = (
        model.block_size - len(prompt_ids)
    )

    if remaining <= 0:
        return None

    token_budget = min(
        max_new_tokens,
        remaining
    )

    idx = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    eos_id = col.tok._tok.token_to_id("</s>")

    actual_vocab_size = (
        col.tok._tok.get_vocab_size()
    )

    synchronize(device)

    start = time.perf_counter()

    out = model.generate(
        idx,
        max_new_tokens=token_budget,
        temperature=0.0,
        top_k=None,
        eos_id=eos_id
    )

    synchronize(device)

    elapsed = time.perf_counter() - start

    generated_ids = out[
        0, len(prompt_ids):
    ].tolist()

    invalid_tokens = sum(
        token_id >= actual_vocab_size
        for token_id in generated_ids
    )

    response = col.tok.decode(
        generated_ids
    ).strip()

    eos_generated = (
        bool(generated_ids)
        and generated_ids[-1] == eos_id
    )

    generated_count = len(generated_ids)

    return {
        "response": response,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": generated_count,
        "eos_generated": eos_generated,
        "invalid_tokens": invalid_tokens,
        "latency_ms": elapsed * 1000,
        "tokens_per_second": (
            generated_count / elapsed
            if elapsed > 0 else 0.0
        )
    }


# --------------------------------------------------
# Teacher-forced evaluation
# --------------------------------------------------

@torch.inference_mode()
def evaluate_teacher_forced(
    model,
    col,
    items,
    device,
    eval_block_size
):

    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0

    skipped = 0
    evaluated = 0

    for prompt, response in items:

        x, y = col.collate([
            (prompt, response)
        ])

        # Use the same context limit across models.
        x = x[:, :eval_block_size].to(device)
        y = y[:, :eval_block_size].to(device)

        mask = y != -100

        supervised = mask.sum().item()

        if supervised == 0:
            skipped += 1
            continue

        logits, _, _ = model(x)

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            ignore_index=-100,
            reduction="sum"
        )

        predictions = logits.argmax(dim=-1)

        correct = (
            (predictions == y) & mask
        ).sum().item()

        total_loss += loss.item()
        total_tokens += supervised
        correct_tokens += correct
        evaluated += 1

    if total_tokens == 0:
        raise RuntimeError(
            "No supervised evaluation tokens."
        )

    mean_loss = total_loss / total_tokens

    perplexity = (
        math.exp(mean_loss)
        if mean_loss < 700 else None
    )

    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "token_accuracy_pct": (
            100 * correct_tokens / total_tokens
        ),
        "supervised_tokens": total_tokens,
        "teacher_forced_evaluated": evaluated,
        "teacher_forced_skipped": skipped
    }


# --------------------------------------------------
# Free generation evaluation
# --------------------------------------------------

def evaluate_generation(
    model,
    col,
    items,
    device,
    max_new_tokens,
    model_name,
    dataset_name
):

    exact_matches = 0
    eos_count = 0
    invalid_tokens = 0

    total_latency = 0.0
    total_generated = 0

    evaluated = 0
    skipped = 0

    details = []

    for i, (prompt, expected) in enumerate(items):

        result = generate_response(
            model,
            col,
            prompt,
            device,
            max_new_tokens
        )

        if result is None:
            skipped += 1
            continue

        exact_match = (
            result["response"] == expected.strip()
            if expected is not None else None
        )

        exact_matches += int(exact_match is True)
        eos_count += int(result["eos_generated"])

        total_latency += result["latency_ms"]

        total_generated += result["generated_tokens"]

        invalid_tokens += result["invalid_tokens"]

        evaluated += 1

        details.append({
            "model": model_name,
            "dataset": dataset_name,
            "example": i + 1,
            "prompt": prompt,
            "expected": expected,
            "generated": result["response"],
            "exact_match": exact_match,
            "eos_generated": result["eos_generated"],
            "prompt_tokens": result["prompt_tokens"],
            "generated_tokens": result["generated_tokens"],
            "invalid_tokens": result["invalid_tokens"],
            "latency_ms": result["latency_ms"],
            "tokens_per_second": result["tokens_per_second"]
        })

        print(
            f"  [{dataset_name}] "
            f"{i + 1}/{len(items)} | "
            f"Exact: {exact_match} | "
            f"EOS: {result['eos_generated']} | "
            f"{result['latency_ms']:.1f} ms"
        )

    has_reference = all(
        expected is not None
        for _, expected in items
    )

    summary = {
        "generation_evaluated": evaluated,
        "generation_skipped": skipped,

        "exact_match_pct": (
            100 * exact_matches / evaluated
            if evaluated and has_reference
            else None
        ),

        "eos_rate_pct": (
            100 * eos_count / evaluated
            if evaluated else None
        ),

        "avg_latency_ms": (
            total_latency / evaluated
            if evaluated else None
        ),

        "tokens_per_second": (
            total_generated / (total_latency / 1000)
            if total_latency > 0 else None
        ),

        "total_generated_tokens": total_generated,
        "invalid_generated_tokens": invalid_tokens
    }

    return summary, details


# --------------------------------------------------
# CSV writer
# --------------------------------------------------

def write_csv(path, rows):

    if not rows:
        return

    fields = list(dict.fromkeys(
        key
        for row in rows
        for key in row.keys()
    ))

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------
# Generate comparison charts
# --------------------------------------------------

def generate_charts(results, reports_dir):

    try:
        import matplotlib.pyplot as plt

    except ImportError:
        print(
            "Matplotlib not installed. "
            "Skipping charts."
        )
        return

    metrics = [
        ("loss", "Evaluation Loss"),
        ("perplexity", "Perplexity"),
        ("token_accuracy_pct", "Token Accuracy (%)"),
        ("exact_match_pct", "Exact Match (%)"),
        ("eos_rate_pct", "EOS Termination (%)"),
        ("avg_latency_ms", "Average Latency (ms)"),
        ("tokens_per_second", "Tokens per Second")
    ]

    for dataset_name in [
        "training",
        "heldout",
        "custom"
    ]:

        for metric, title in metrics:

            rows = [
                row for row in results
                if row["dataset"] == dataset_name
                and row.get(metric) is not None
            ]

            if not rows:
                continue

            names = [
                row["model"] for row in rows
            ]

            values = [
                row[metric] for row in rows
            ]

            plt.figure(figsize=(10, 5))

            bars = plt.bar(names, values)

            plt.bar_label(
                bars,
                fmt="%.2f",
                padding=3
            )

            plt.title(
                f"{title} - {dataset_name}"
            )

            plt.ylabel(title)
            plt.xticks(rotation=20)
            plt.margins(y=0.15)
            plt.tight_layout()

            plt.savefig(
                reports_dir /
                f"{dataset_name}_{metric}.png",
                dpi=150
            )

            plt.close()


# --------------------------------------------------
# Print benchmark summary
# --------------------------------------------------

def print_summary(results):

    print("\n" + "=" * 100)
    print("SFT BENCHMARK SUMMARY")
    print("=" * 100)

    for dataset_name in [
        "training",
        "heldout",
        "custom"
    ]:

        print(f"\nDataset: {dataset_name}")

        print(
            f"{'Model':<22}"
            f"{'Loss':>10}"
            f"{'Token Acc':>12}"
            f"{'Exact':>10}"
            f"{'EOS':>10}"
            f"{'Tok/sec':>12}"
        )

        print("-" * 76)

        for row in results:

            if row["dataset"] != dataset_name:
                continue

            def fmt(key):

                value = row.get(key)

                return (
                    f"{value:.2f}"
                    if value is not None
                    else "-"
                )

            print(
                f"{row['model']:<22}"
                f"{fmt('loss'):>10}"
                f"{fmt('token_accuracy_pct'):>12}"
                f"{fmt('exact_match_pct'):>10}"
                f"{fmt('eos_rate_pct'):>10}"
                f"{fmt('tokens_per_second'):>12}"
            )


# --------------------------------------------------
# Main benchmark
# --------------------------------------------------

def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--runs",
        type=str,
        default=str(ROOT / "runs")
    )

    p.add_argument(
        "--reports",
        type=str,
        default=str(ROOT / "reports")
    )

    p.add_argument(
        "--bpe_dir",
        type=str,
        default=str(
            ROOT.parent /
            "part_4/runs/part4-demo/tokenizer"
        )
    )

    p.add_argument(
        "--train_examples",
        type=int,
        default=24
    )

    p.add_argument(
        "--heldout_start",
        type=int,
        default=1000
    )

    p.add_argument(
        "--heldout_examples",
        type=int,
        default=24
    )

    p.add_argument(
        "--eval_block_size",
        type=int,
        default=256
    )

    p.add_argument(
        "--tokens",
        type=int,
        default=128
    )

    p.add_argument(
        "--cpu",
        action="store_true"
    )

    args = p.parse_args()

    torch.manual_seed(0)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        and not args.cpu
        else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    reports_dir = Path(args.reports)

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoints = discover_checkpoints(
        Path(args.runs)
    )

    print("\nDiscovered checkpoints:")

    for ckpt in checkpoints:
        print(" ", ckpt)

    train_items = load_eval_dataset(
        f"train[:{args.train_examples}]"
    )

    heldout_end = (
        args.heldout_start +
        args.heldout_examples
    )

    heldout_items = load_eval_dataset(
        f"train[{args.heldout_start}:{heldout_end}]"
    )

    custom_items = [
        (prompt, None)
        for prompt in CUSTOM_PROMPTS
    ]

    results = []
    all_details = []
    failures = []

    for checkpoint in checkpoints:

        model_name = checkpoint.parent.name

        print("\n" + "=" * 80)
        print("MODEL:", model_name)
        print("=" * 80)

        model = None
        col = None

        try:

            model, col, cfg = load_model(
                checkpoint,
                device,
                Path(args.bpe_dir)
            )

            eval_block_size = min(
                args.eval_block_size,
                model.block_size
            )

            params = sum(
                p.numel()
                for p in model.parameters()
            )

            print("Parameters:", params)
            print("Configuration:", cfg)

            # Warm up model before latency tests.
            generate_response(
                model,
                col,
                "Hello",
                device,
                max_new_tokens=5
            )

            datasets = [
                ("training", train_items),
                ("heldout", heldout_items),
                ("custom", custom_items)
            ]

            for dataset_name, items in datasets:

                print(
                    f"\nEvaluating {dataset_name}"
                )

                row = {
                    "model": model_name,
                    "dataset": dataset_name,
                    "parameters": params,
                    "block_size": cfg["block_size"],
                    "eval_block_size": eval_block_size,
                    "vocab_size": cfg["vocab_size"],
                    "n_layer": cfg["n_layer"],
                    "n_head": cfg["n_head"],
                    "n_embd": cfg["n_embd"],
                    "device": str(device),
                    "max_new_tokens": args.tokens
                }

                if dataset_name != "custom":

                    teacher_metrics = (
                        evaluate_teacher_forced(
                            model,
                            col,
                            items,
                            device,
                            eval_block_size
                        )
                    )

                    row.update(teacher_metrics)

                generation_metrics, details = (
                    evaluate_generation(
                        model,
                        col,
                        items,
                        device,
                        args.tokens,
                        model_name,
                        dataset_name
                    )
                )

                row.update(generation_metrics)

                results.append(row)
                all_details.extend(details)

        except Exception as exc:

            print(
                f"FAILED: {model_name}: {exc}"
            )

            failures.append({
                "model": model_name,
                "error": str(exc)
            })

        finally:

            del model
            del col

            gc.collect()

            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Save summary metrics
    write_csv(
        reports_dir / "benchmark_results.csv",
        results
    )

    # Save individual responses
    write_csv(
        reports_dir / "benchmark_responses.csv",
        all_details
    )

    # Save structured JSON report
    report = {
        "device": str(device),
        "dataset": "tatsu-lab/alpaca",
        "training_split": (
            f"train[:{args.train_examples}]"
        ),
        "heldout_split": (
            f"train[{args.heldout_start}:{heldout_end}]"
        ),
        "results": results,
        "responses": all_details,
        "failures": failures
    }

    with open(
        reports_dir / "benchmark_results.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False
        )

    generate_charts(
        results,
        reports_dir
    )

    print_summary(results)

    print("\nReports saved to:", reports_dir)

    if failures:
        print("\nFailed models:", failures)

    if not results:
        raise RuntimeError(
            "No benchmark results were generated."
        )

    print("\nBenchmark complete.")


if __name__ == "__main__":
    main()
