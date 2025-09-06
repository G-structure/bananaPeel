from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Dict

import gradio as gr
from PIL import Image

from .cloaker import cloak_image
from .eval_harness_gemini import run_eval_suite


def _cloak(img: Image.Image, preset: str, eps: float):
    cfg: Dict = {
        "mode": "dct" if preset == "Robust" else "pixel",
        "profile": preset.lower(),
        "eps": float(eps),
        "steps": 100 if preset == "Fast" else 150,
        "no_id_loss": True,  # default to offline-safe in UI
    }
    out_img, _ = cloak_image(img, cfg)
    return out_img


def _evaluate():
    # Use default repo paths for a simple, offline-friendly evaluation.
    images_dir = str(Path("assets/images"))
    out_dir = str(Path("artifacts"))
    prompts = str(Path("assets/prompts.json"))
    return run_eval_suite(images_dir, out_dir, prompts)


def build_ui():
    with gr.Blocks() as demo:
        gr.Markdown("# BananaPeel — Privacy Cloak (Demo)")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Upload image")
                preset = gr.Radio(["Fast", "Robust"], value="Robust", label="Preset")
                eps = gr.Slider(0.0, 0.1, value=0.0235, step=0.001, label="Epsilon (L_inf budget)")
                btn = gr.Button("Cloak")
            with gr.Column():
                out = gr.Image(type="pil", label="Cloaked image")
        with gr.Row():
            eval_btn = gr.Button("Run Eval (mock if offline)")
            eval_out = gr.Textbox(label="Results CSV path")

        btn.click(_cloak, inputs=[inp, preset, eps], outputs=[out])
        eval_btn.click(_evaluate, inputs=[], outputs=[eval_out])
    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch()
