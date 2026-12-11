from collator_sft import SFTCollator
from formatters import Example, format_example, format_prompt_only


def test_masking_sets_prompt_to_ignore():

    col = SFTCollator(
        block_size=256,
        bpe_dir='../part_4/runs/part4-demo/tokenizer'
    )

    text = "this is a tiny test.."
    response = "OK"

    x, y = col.collate([(text, response)])

    prefix_text = format_prompt_only(text).replace('</s>', '')
    full_text = format_example(Example(text, response))

    prompt_ids = col.encode(prefix_text)
    full_ids = col.encode(full_text)[:col.block_size]

    n_prompt = len(prompt_ids)
    n_tokens = len(full_ids)

    # 1. Verify tensor shapes
    assert x.shape == (1, 256)
    assert y.shape == (1, 256)

    # 2. Verify BPE prompt alignment
    assert full_ids[:n_prompt] == prompt_ids, (
        "Prompt tokenization differs from full-text tokenization"
    )

    # 3. Verify input tokens
    assert x[0, :n_tokens].tolist() == full_ids

    # 4. Verify instruction masking
    assert (y[0, :n_prompt - 1] == -100).all()

    # 5. Verify first response token
    assert y[0, n_prompt - 1].item() == full_ids[n_prompt]

    # 6. Verify response next-token alignment
    for t in range(n_prompt - 1, n_tokens - 1):
        assert y[0, t].item() == full_ids[t + 1]

    # 7. Verify last token and padding masking
    assert (y[0, n_tokens - 1:] == -100).all()

    # 8. Verify response contributes to training
    assert (y[0] != -100).sum().item() > 0