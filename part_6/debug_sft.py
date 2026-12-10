from dataset_sft import load_tiny_hf
from collator_sft import SFTCollator
from formatters import Example, format_example, format_prompt_only

items = load_tiny_hf(
    split="train[:24]",
    sample_dataset=False
)

col = SFTCollator(
    block_size=256,
    bpe_dir="../part_4/runs/part4-demo/tokenizer"
)

truncated = 0
mismatched = 0
no_response = 0
lengths = []

for i, item in enumerate(items):

    prompt_text = format_prompt_only(
        item.prompt
    ).replace("</s>", "")

    full_text = format_example(
        Example(item.prompt, item.response)
    )

    prompt_ids = col.encode(prompt_text)
    full_ids = col.encode(full_text)

    prompt_len = len(prompt_ids)
    total_len = len(full_ids)

    lengths.append(total_len)

    prefix_match = full_ids[:prompt_len] == prompt_ids
    is_truncated = total_len > col.block_size

    x, y = col.collate([
        (item.prompt, item.response)
    ])

    supervised = (y != -100).sum().item()

    if is_truncated:
        truncated += 1

    if not prefix_match:
        mismatched += 1

    if supervised == 0:
        no_response += 1

    print(f"\nExample {i + 1}")
    print("Prompt:", item.prompt[:80])
    print("Prompt tokens:", prompt_len)
    print("Total tokens:", total_len)
    print("Prefix match:", prefix_match)
    print("Truncated:", is_truncated)
    print("Supervised tokens:", supervised)

print("\n" + "=" * 50)
print("SFT DATASET DIAGNOSTICS")
print("=" * 50)

print("Total examples:", len(items))
print("Block size:", col.block_size)
print("Truncated examples:", truncated)
print("Prefix mismatches:", mismatched)
print("Examples with no supervised tokens:", no_response)

if lengths:
    print("Minimum sequence length:", min(lengths))
    print("Maximum sequence length:", max(lengths))
    print("Average sequence length:", sum(lengths) / len(lengths))