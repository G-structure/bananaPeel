from __future__ import annotations

import json
from pathlib import Path

import torch

from banana_peel.surrogates import DiffusersSurrogate


def main():
    Path("artifacts").mkdir(parents=True, exist_ok=True)
    prompt = "a portrait of a person in studio lighting"
    surrogate = DiffusersSurrogate(model="pixart")
    if not surrogate.load():
        print("Could not load PixArt-Σ pipeline (offline or unavailable).")
        return
    stats = surrogate.sample_and_probe(prompt=prompt, steps=4, guidance_scale=5.0, subject_tokens=["person"]) 
    (Path("artifacts") / "pixart_attn_stats.json").write_text(json.dumps(stats, indent=2))
    print("PixArt early-step attention stats saved.")


if __name__ == "__main__":
    main()
