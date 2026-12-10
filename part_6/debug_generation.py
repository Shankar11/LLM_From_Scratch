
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


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# Load existing SFT checkpoint
ckpt = torch.load(
    "runs/sft-demo/model_last.pt",
    map_location=device
)

cfg = ckpt.get("config", {})

# Load existing tokenizer
col = SFTCollator(
    block_size=cfg.get("block_size", 256),
    bpe_dir="../part_4/runs/part4-demo/tokenizer"
)

# Reconstruct existing model
model = GPTModern(
    vocab_size=cfg.get("vocab_size", col.vocab_size),
    block_size=cfg.get("block_size", 256),
    n_layer=cfg.get("n_layer", 2),
    n_head=cfg.get("n_head", 2),
    n_embd=cfg.get("n_embd", 128),
    use_rmsnorm=cfg.get("use_rmsnorm", True),
    use_swiglu=cfg.get("use_swiglu", True),
    rope=cfg.get("rope", True)
).to(device)

model.load_state_dict(ckpt["model"])
model.eval()

eos_id = col.tok._tok.token_to_id("</s>")

prompts = [
    "What does DNA stand for?",
    "What is the capital of France?",
    "What are the three primary colors?"
]


@torch.no_grad()
def generate_without_cache(idx, max_new_tokens=50):

    for _ in range(max_new_tokens):

        idx_cond = idx[:, -model.block_size:]

        start_pos = idx.size(1) - idx_cond.size(1)

        logits, _, _ = model(
            idx_cond,
            kv_cache_list=None,
            start_pos=start_pos
        )

        next_id = torch.argmax(
            logits[:, -1, :],
            dim=-1,
            keepdim=True
        )

        idx = torch.cat(
            [idx, next_id],
            dim=1
        )

        if eos_id is not None:
            if (next_id == eos_id).all():
                break

    return idx


for prompt in prompts:

    print("\n" + "=" * 70)
    print("PROMPT:", prompt)
    print("=" * 70)

    prompt_text = format_prompt_only(
        prompt
    ).replace("</s>", "")

    ids = col.encode(prompt_text)

    idx = torch.tensor(
        [ids],
        dtype=torch.long,
        device=device
    )

    orig_len = idx.size(1)

    # Cached generation
    with torch.no_grad():

        cached = model.generate(
            idx.clone(),
            max_new_tokens=50,
            temperature=0.0,
            top_k=None,
            eos_id=eos_id
        )

    cached_ids = cached[0, orig_len:].tolist()

    # Uncached generation
    uncached = generate_without_cache(
        idx.clone(),
        max_new_tokens=50
    )

    uncached_ids = uncached[0, orig_len:].tolist()

    print("\nWITH KV CACHE:")
    print(col.tok.decode(cached_ids))

    print("\nWITHOUT KV CACHE:")
    print(col.tok.decode(uncached_ids))

    print("\nToken sequences identical:",
          cached_ids == uncached_ids)

    print("Cached tokens:", len(cached_ids))
    print("Uncached tokens:", len(uncached_ids))

    for i, (a, b) in enumerate(
        zip(cached_ids, uncached_ids)
    ):
        if a != b:
            print("First differing position:", i)
            print("Cached token ID:", a)
            print("Uncached token ID:", b)
            break

print("\nGeneration diagnostics complete.")


print("\n" + "=" * 70)
print("KV CACHE LOGIT CONSISTENCY TEST")
print("=" * 70)

prompt = "What does DNA stand for?"

prompt_text = format_prompt_only(
    prompt
).replace("</s>", "")

ids = col.encode(prompt_text)

idx = torch.tensor(
    [ids],
    dtype=torch.long,
    device=device
)

with torch.no_grad():

    # Full sequence without cache
    full_logits, _, _ = model(idx)

    # Process all except the final token
    prefix = idx[:, :-1]

    _, _, caches = model(
        prefix,
        start_pos=0
    )

    # Process the final token using the cache
    cached_logits, _, _ = model(
        idx[:, -1:],
        kv_cache_list=caches,
        start_pos=prefix.size(1)
    )

    full_last = full_logits[:, -1, :]
    cached_last = cached_logits[:, -1, :]

    diff = (
        full_last - cached_last
    ).abs()

    print("Maximum logit difference:",
          diff.max().item())

    print("Mean logit difference:",
          diff.mean().item())

    print("Logits approximately equal:",
          torch.allclose(
              full_last,
              cached_last,
              atol=1e-4,
              rtol=1e-4
          ))

    print("Full attention prediction:",
          full_last.argmax(dim=-1).item())

    print("Cached attention prediction:",
          cached_last.argmax(dim=-1).item())