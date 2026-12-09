from __future__ import annotations
from typing import List, Dict, Tuple
from dataclasses import dataclass
import os
import traceback

try:
    from datasets import load_dataset
except Exception:
    print("Couldn't import datasets. Will use fallback data only.")
    traceback.print_exc()
    load_dataset = None

from formatters import Example


@dataclass
class SFTItem:
    prompt: str
    response: str


def load_tiny_hf(
    split: str = "train[:200]",
    sample_dataset: bool = False
) -> List[SFTItem]:
    """
    Try to load a tiny instruction dataset from HF;
    fallback to a baked-in list.

    We use Alpaca schema (instruction, input, output)
    and keep only a slice.
    """

    items: List[SFTItem] = []

    if load_dataset is not None and not sample_dataset:

        dataset_names = [
            "tatsu-lab/alpaca",
            "yahma/alpaca-cleaned"
        ]

        for dataset_name in dataset_names:
            try:
                print(f"[Dataset] Loading {dataset_name}")
                print(f"[Dataset] Split: {split}")

                ds = load_dataset(dataset_name, split=split)

                for row in ds:
                    instr = row.get("instruction", "").strip()
                    inp = row.get("input", "").strip()
                    out = row.get("output", "").strip()

                    if inp:
                        instr = instr + "\n" + inp

                    if instr and out:
                        items.append(
                            SFTItem(
                                prompt=instr,
                                response=out
                            )
                        )

                if items:
                    print(
                        f"[Dataset] Successfully loaded "
                        f"{len(items)} items from {dataset_name}"
                    )
                    break

            except Exception as e:
                print(f"[Dataset] Failed to load {dataset_name}")
                print(f"[Dataset] Error: {e}")
                traceback.print_exc()
                items.clear()

    if not items:

        print("[Dataset] WARNING: Using fallback dataset.")

        # fallback tiny list
        seeds = [
            ("First prime number", "2"),
            ("What are the three primary colors?", "red"),
            ("Device name which points to direction?", "compass"),
        ]

        items = [
            SFTItem(prompt=p, response=r)
            for p, r in seeds
        ]

    return items