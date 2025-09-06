from __future__ import annotations

import json
from pathlib import Path

import torch

from banana_peel.hooks import register_cross_attention_hooks


def main():
    Path("artifacts").mkdir(parents=True, exist_ok=True)
    try:
        from diffusers import PixArtSigmaPipeline
        import PIL.Image as Image
    except Exception as e:
        print("Diffusers/PixArt not available:", e)
        return

    # Attempt to load a PixArt-Σ pipeline; will download weights if online
    try:
        pipe = PixArtSigmaPipeline.from_pretrained(
            "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        if torch.cuda.is_available():
            pipe = pipe.to("cuda")
    except Exception as e:
        print("Failed to load PixArt-Σ:", e)
        return

    prompt = "a portrait of a person in studio lighting"
    with register_cross_attention_hooks(pipe, subject_tokens=["person"], layers="early", ring_mask=None) as rec:
        try:
            img = pipe(prompt=prompt, num_inference_steps=4, guidance_scale=5.0).images[0]
        except Exception as e:
            print("Pipeline run failed (likely offline weights):", e)
            return

    stats = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in rec.items()}
    (Path("artifacts") / "pixart_attn_stats.json").write_text(json.dumps(stats, indent=2))
    img.save(Path("artifacts") / "pixart_sample.png")
    print("PixArt early-step attention stats saved.")


if __name__ == "__main__":
    main()

