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

from .eval_harness_gemini import run_eval_suite

# Add adapters to path for HunyuanWorld runner
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))


# BananaPeel cloaking function - available if needed for separate privacy project
def _cloak(img: Image.Image, preset: str, eps: float):
    # This functionality moved to separate BananaPeel privacy project
    # For HunyuanWorld demos, we use images directly without privacy processing
    return img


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


def _process_user_image(image: Image.Image) -> tuple[Image.Image, dict]:
    """Process user image - no privacy cloaking in HunyuanWorld demo"""
    # Return image as-is for HunyuanWorld generation
    # Privacy processing would be handled in separate BananaPeel project
    metrics = {"status": "No privacy processing applied"}
    return image, metrics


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
                           use_mock: bool) -> tuple[Image.Image, Image.Image, str, dict]:
    """Complete world generation pipeline"""
    
    # Create temp directory
    os.makedirs("artifacts/world_temp", exist_ok=True)
    
    # Step 1: Process user image (no privacy cloaking in HunyuanWorld demo)
    if user_image is not None:
        processing_image, process_metrics = _process_user_image(user_image)
        status = f"✅ Image processed\n"
    else:
        processing_image = user_image
        process_metrics = {}
        status = "📝 Text-only generation\n"
    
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
    return processing_image, ref_image, status, process_metrics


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
    """HunyuanWorld interactive generation UI"""
    with gr.Blocks(title="HunyuanWorld - 3D World Generator", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🌍 HunyuanWorld Interactive Demo
        ## Text & Image to Immersive 3D Worlds
        
        **Pipeline**: Text prompt or image → Nano-Banana reference → HunyuanWorld 3D scene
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
                user_img = gr.Image(type="pil", label="Upload Reference Image", height=200)
                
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
                    use_mock = gr.Checkbox(
                        value=not (HUNYUAN_AVAILABLE and GEMINI_AVAILABLE),
                        label="🎭 Mock Mode (no API calls)"
                    )
                
                generate_btn = gr.Button("🚀 Generate World", variant="primary")
            
            # Output columns
            with gr.Column(scale=1):
                gr.Markdown("### 🖼️ Processed Image")
                processed_img = gr.Image(type="pil", label="Input Image", height=200)
                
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
                    label="Generation Metrics",
                    visible=True
                )
        
        # Additional info
        with gr.Row():
            gr.Markdown("""
            ### 🌍 HunyuanWorld Features
            - **Text-to-World**: Generate immersive 3D environments from text descriptions
            - **Image-to-World**: Use reference images to guide world generation
            - **Panoramic Proxy**: Creates 360° immersive experiences
            - **Mesh Export**: Compatible with standard 3D pipelines  
            - **Interactive Objects**: Disentangled object representations
            
            ### 🎨 Generation Pipeline
            - **Nano-Banana Integration**: Leverages Gemini 2.5 Flash Image for reference generation
            - **Mock Mode**: Full demo capabilities without API credentials
            - **Real-time Status**: Monitor generation progress and results
            """)
        
        # Wire up the interface
        generate_btn.click(
            _world_editing_pipeline,
            inputs=[
                user_img, prompt, fg1_labels, fg2_labels, 
                scene_type, use_mock
            ],
            outputs=[processed_img, reference_img, status_output, metrics_output]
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
