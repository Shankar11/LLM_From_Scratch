
from __future__ import annotations

import torch
import sys
from pathlib import Path as _P

sys.path.append(
    str(_P(__file__).resolve().parents[1] / "part_3")
)

from model_modern import GPTModern
from collator_sft import SFTCollator
from formatters import format_prompt_only
from dataset_sft import load_tiny_hf


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# Load trained SFT checkpoint
ckpt = torch.load(
    "runs/sft-demo/model_last.pt",
    map_location=device
)

cfg = ckpt["config"]

# Load tokenizer
col = SFTCollator(
    block_size=cfg["block_size"],
    bpe_dir="../part_4/runs/part4-demo/tokenizer"
)

# Reconstruct model
model = GPTModern(
    vocab_size=cfg["vocab_size"],
    block_size=cfg["block_size"],
    n_layer=cfg["n_layer"],
    n_head=cfg["n_head"],
    n_embd=cfg["n_embd"],
    use_rmsnorm=cfg.get("use_rmsnorm", True),
    use_swiglu=cfg.get("use_swiglu", True),
    rope=cfg.get("rope", True)
).to(device)

model.load_state_dict(ckpt["model"])
model.eval()

# Load the same training dataset
items = load_tiny_hf(
    split="train[:24]",
    sample_dataset=False
)

if len(items) != 24:
    raise RuntimeError(
        "Expected 24 training examples."
    )

eos_id = col.tok._tok.token_to_id("</s>")

exact_matches = 0
eos_count = 0
correct_tokens = 0
total_tokens = 0
evaluated = 0
skipped = 0

for i, item in enumerate(items):

    prompt_text = format_prompt_only(
        item.prompt
    ).replace("</s>", "")

    prompt_ids = col.encode(prompt_text)

    # Teacher-forced token accuracy
    x, y = col.collate([
        (item.prompt, item.response)
    ])

    x = x.to(device)
    y = y.to(device)

    with torch.no_grad():

        logits, loss, _ = model(x, y)

        predictions = logits.argmax(dim=-1)

        mask = y != -100

        correct_tokens += (
            (predictions == y) & mask
        ).sum().item()

        total_tokens += mask.sum().item()

    # Check whether full response fits
    expected_ids = col.encode(
        item.response.strip() + "</s>"
    )

    if (
        len(prompt_ids) + len(expected_ids)
        > model.block_size
    ):
        skipped += 1
        print(f"\nExample {i + 1}: "
              "Skipped full generation (context limit)")
        continue

    idx = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    max_tokens = min(
        len(expected_ids) + 20,
        model.block_size - len(prompt_ids)
    )

    # Deterministic generation
    with torch.no_grad():

        out = model.generate(
            idx,
            max_new_tokens=max_tokens,
            temperature=0.0,
            top_k=3,
            eos_id=eos_id
        )

    generated_ids = out[
        0, len(prompt_ids):
    ].tolist()

    stopped = (
        bool(generated_ids)
        and generated_ids[-1] == eos_id
    )

    generated = col.tok.decode(
        generated_ids
    ).strip()

    expected = item.response.strip()

    exact = generated == expected

    exact_matches += int(exact)
    eos_count += int(stopped)
    evaluated += 1

    print("\n" + "=" * 70)
    print("Example:", i + 1)
    print("PROMPT:", item.prompt)
    print("\nEXPECTED:")
    print(expected)
    print("\nGENERATED:")
    print(generated)
    print("\nExact match:", exact)
    print("EOS generated:", stopped)
    print("Loss:", round(loss.item(), 4))


print("\n" + "=" * 70)
print("SFT EVALUATION SUMMARY")
print("=" * 70)

print("Total examples:", len(items))
print("Generation evaluated:", evaluated)
print("Generation skipped:", skipped)
print("Exact matches:", exact_matches)

if evaluated:
    print(
        "Exact match accuracy:",
        round(100 * exact_matches / evaluated, 2),
        "%"
    )

    print(
        "EOS termination rate:",
        round(100 * eos_count / evaluated, 2),
        "%"
    )

if total_tokens:
    print(
        "Teacher-forced token accuracy:",
        round(100 * correct_tokens / total_tokens, 2),
        "%"
    )
