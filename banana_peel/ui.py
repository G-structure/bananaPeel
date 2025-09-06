from __future__ import annotations

import json
import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Dict, Optional, List
import time

import gradio as gr
from PIL import Image

from .cloaker import cloak_image
from .eval_harness_gemini import run_eval_suite
from .metrics import lpips_score, identity_cosine

# Add adapters to path for HunyuanWorld runner
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))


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


# World generation functions
try:
    from adapters.hunyuan_world_runner import HunyuanWorldRunner, HUNYUAN_AVAILABLE
    from scripts.nano_banana_smoke import generate_image_with_gemini, mock_generate_image, GEMINI_AVAILABLE
except ImportError:
    HUNYUAN_AVAILABLE = False
    GEMINI_AVAILABLE = False


def _generate_nano_banana_reference(prompt: str, use_mock: bool = False) -> tuple[Image.Image, str]:
    """Generate reference image using Nano-Banana"""
    if use_mock or not GEMINI_AVAILABLE:
        # Use mock generation
        output_path = f"artifacts/world_temp/nano_banana_{int(time.time())}.png"
        result = mock_generate_image(prompt, output_path)
        return Image.open(output_path), f"Mock generation: {result.get('model', 'mock-nano-banana')}"
    else:
        try:
            output_path = f"artifacts/world_temp/nano_banana_{int(time.time())}.png"
            result = generate_image_with_gemini(prompt, output_path)
            if result["success"]:
                return Image.open(output_path), f"Generated with {result.get('model', 'gemini-2.5-flash')}"
            else:
                return None, f"Error: {result.get('error', 'Unknown error')}"
        except Exception as e:
            return None, f"Error: {str(e)}"


def _cloak_user_image(image: Image.Image, preset: str = "Robust") -> tuple[Image.Image, dict]:
    """Cloak user image for privacy protection"""
    cfg: Dict = {
        "mode": "dct" if preset == "Robust" else "pixel",
        "profile": preset.lower(),
        "eps": 0.0235,
        "steps": 150 if preset == "Robust" else 100,
        "no_id_loss": True,
    }
    
    # Cloak the image
    cloaked_img, manifest = cloak_image(image, cfg)
    
    # Compute metrics if possible
    metrics = {}
    try:
        import torch
        import numpy as np
        
        def pil_to_tensor(img):
            arr = np.array(img.convert("RGB"))
            return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        
        orig_tensor = pil_to_tensor(image).unsqueeze(0)
        cloak_tensor = pil_to_tensor(cloaked_img).unsqueeze(0)
        
        lpips_val = lpips_score(orig_tensor, cloak_tensor)
        metrics["lpips"] = float(lpips_val)
        
        # Also compute identity similarity if possible
        try:
            id_sim = identity_cosine(orig_tensor, cloak_tensor)
            metrics["identity_similarity"] = float(id_sim)
        except:
            metrics["identity_similarity"] = "N/A"
            
    except Exception as e:
        metrics["lpips"] = f"Error: {e}"
        metrics["identity_similarity"] = "N/A"
    
    return cloaked_img, metrics


def _generate_world_scene(reference_image: Image.Image, 
                         prompt: str,
                         fg1_labels: str,
                         fg2_labels: str,
                         scene_type: str = "outdoor",
                         use_mock: bool = False) -> tuple[Optional[str], str]:
    """Generate 3D world scene from reference image"""
    
    if use_mock or not HUNYUAN_AVAILABLE:
        # Mock world generation
        os.makedirs("artifacts/world_temp", exist_ok=True)
        mock_world_path = f"artifacts/world_temp/mock_world_{int(time.time())}.txt"
        with open(mock_world_path, 'w') as f:
            f.write(f"Mock 3D World Generation\n")
            f.write(f"Prompt: {prompt}\n")
            f.write(f"FG1 Labels: {fg1_labels}\n")
            f.write(f"FG2 Labels: {fg2_labels}\n")
            f.write(f"Scene Type: {scene_type}\n")
        return mock_world_path, "Mock world generated (HunyuanWorld not available)"
    
    try:
        # Save reference image temporarily
        temp_ref_path = f"artifacts/world_temp/reference_{int(time.time())}.png"
        reference_image.save(temp_ref_path)
        
        # Initialize HunyuanWorld runner
        runner = HunyuanWorldRunner(lite_mode=True, enable_cpu_offload=True)
        
        # Parse labels
        labels_fg1 = fg1_labels.split() if fg1_labels.strip() else []
        labels_fg2 = fg2_labels.split() if fg2_labels.strip() else []
        
        # Generate world
        output_path = f"artifacts/world_temp/world_{int(time.time())}"
        result = runner.generate_complete_world(
            image_path=temp_ref_path,
            prompt=prompt,
            labels_fg1=labels_fg1,
            labels_fg2=labels_fg2,
            classes=scene_type,
            output_path=output_path
        )
        
        if result["world_result"]["success"]:
            return output_path, f"World generated successfully in {output_path}"
        else:
            return None, f"World generation failed: {result['world_result'].get('error', 'Unknown error')}"
            
    except Exception as e:
        return None, f"Error in world generation: {str(e)}"


def _world_editing_pipeline(user_image: Image.Image,
                           prompt: str,
                           fg1_labels: str,
                           fg2_labels: str,
                           scene_type: str,
                           use_cloaking: bool,
                           use_mock: bool) -> tuple[Image.Image, Image.Image, str, dict]:
    """Complete world editing pipeline with privacy protection"""
    
    # Create temp directory
    os.makedirs("artifacts/world_temp", exist_ok=True)
    
    # Step 1: Cloak user image if requested
    if use_cloaking and user_image is not None:
        cloaked_image, cloak_metrics = _cloak_user_image(user_image, "Robust")
        processing_image = cloaked_image
        status = f"✅ Image cloaked (LPIPS: {cloak_metrics.get('lpips', 'N/A')})\n"
    else:
        processing_image = user_image
        cloak_metrics = {}
        status = "⚠️  Using uncloaked image\n"
    
    # Step 2: Generate reference with Nano-Banana
    if prompt:
        ref_image, ref_status = _generate_nano_banana_reference(prompt, use_mock)
        if ref_image is None:
            return processing_image, None, f"{status}❌ Reference generation failed: {ref_status}", cloak_metrics
        status += f"✅ Reference generated: {ref_status}\n"
    else:
        ref_image = processing_image
        status += "🖼️  Using uploaded image as reference\n"
    
    # Step 3: Generate 3D world
    world_path, world_status = _generate_world_scene(
        ref_image, prompt, fg1_labels, fg2_labels, scene_type, use_mock
    )
    status += f"🌍 World: {world_status}\n"
    
    # Return results
    return processing_image, ref_image, status, cloak_metrics


def build_ui(mode: str = "cloak"):
    """
    Build the UI with different modes
    Args:
        mode: 'cloak' for original cloaking demo, 'world' for world editing
    """
    if mode == "world":
        return build_world_ui()
    else:
        return build_cloak_ui()


def build_cloak_ui():
    """Original cloaking UI"""
    with gr.Blocks(title="BananaPeel - Privacy Cloak") as demo:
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


def build_world_ui():
    """New world editing UI with privacy protection"""
    with gr.Blocks(title="BananaPeel - World Editor", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🍌🌍 BananaPeel × HunyuanWorld
        ## Privacy-Preserving Interactive World Generation
        
        **Pipeline**: Upload face → Privacy cloak → Nano-Banana reference → HunyuanWorld 3D scene
        """)
        
        # Status indicators
        with gr.Row():
            status_hunyuan = gr.Markdown(
                f"🌍 **HunyuanWorld**: {'✅ Available' if HUNYUAN_AVAILABLE else '❌ Not Available (mock mode)'}"
            )
            status_gemini = gr.Markdown(
                f"🍌 **Nano-Banana**: {'✅ Available' if GEMINI_AVAILABLE else '❌ Not Available (mock mode)'}"
            )
        
        with gr.Row():
            # Input column
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Input")
                user_img = gr.Image(type="pil", label="Upload Face Image", height=200)
                
                prompt = gr.Textbox(
                    label="Scene Prompt",
                    placeholder="cozy studio with warm lighting",
                    value="isometric room with skylight"
                )
                
                with gr.Row():
                    fg1_labels = gr.Textbox(
                        label="Foreground Objects 1",
                        placeholder="stones sculptures",
                        value=""
                    )
                    fg2_labels = gr.Textbox(
                        label="Foreground Objects 2", 
                        placeholder="trees mountains",
                        value=""
                    )
                
                scene_type = gr.Radio(
                    choices=["outdoor", "indoor"],
                    value="outdoor",
                    label="Scene Type"
                )
                
                with gr.Row():
                    use_cloaking = gr.Checkbox(
                        value=True,
                        label="🛡️ Enable Privacy Cloaking"
                    )
                    use_mock = gr.Checkbox(
                        value=not (HUNYUAN_AVAILABLE and GEMINI_AVAILABLE),
                        label="🎭 Mock Mode (no API calls)"
                    )
                
                generate_btn = gr.Button("🚀 Generate World", variant="primary")
            
            # Output columns
            with gr.Column(scale=1):
                gr.Markdown("### 🛡️ Privacy Protection")
                cloaked_img = gr.Image(type="pil", label="Cloaked Image", height=200)
                
                gr.Markdown("### 🎨 Reference Generation")
                reference_img = gr.Image(type="pil", label="Nano-Banana Reference", height=200)
            
            with gr.Column(scale=1):
                gr.Markdown("### 📊 Status & Metrics")
                status_output = gr.Textbox(
                    label="Processing Status",
                    lines=8,
                    interactive=False
                )
                
                metrics_output = gr.JSON(
                    label="Privacy Metrics",
                    visible=True
                )
        
        # Additional info
        with gr.Row():
            gr.Markdown("""
            ### 🔒 Privacy Features
            - **Identity Cloaking**: Uses BananaPeel's dual-head defense against identity recontextualization
            - **Defensive Only**: All generated content is privacy-preserving, no deepfake creation
            - **Metrics Monitoring**: Real-time LPIPS and InsightFace similarity tracking
            
            ### 🌍 World Generation
            - **Panoramic Proxy**: Creates 360° immersive experiences
            - **Mesh Export**: Compatible with standard 3D pipelines  
            - **Interactive Objects**: Disentangled object representations
            """)
        
        # Wire up the interface
        generate_btn.click(
            _world_editing_pipeline,
            inputs=[
                user_img, prompt, fg1_labels, fg2_labels, 
                scene_type, use_cloaking, use_mock
            ],
            outputs=[cloaked_img, reference_img, status_output, metrics_output]
        )
    
    return demo


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="BananaPeel UI")
    parser.add_argument("--mode", choices=["cloak", "world"], default="cloak",
                       help="UI mode: 'cloak' for privacy demo, 'world' for world editing")
    parser.add_argument("--port", type=int, default=7860, help="Port to run on")
    parser.add_argument("--share", action="store_true", help="Create public link")
    args = parser.parse_args()
    
    ui = build_ui(mode=args.mode)
    ui.launch(server_port=args.port, share=args.share)
