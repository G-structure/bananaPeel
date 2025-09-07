#!/usr/bin/env python3
"""
HunyuanWorld-1.0 Runner Adapter for BananaPeel
Provides a simple Python API and CLI for HunyuanWorld generation
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Optional, List, Dict, Any
from PIL import Image
import torch
from typing import Optional, List, Dict, Any

def _get_env_var(name: str) -> Optional[str]:
    v = os.environ.get(name)
    if v:
        return v.strip()
    return None

def _read_hf_token_from_envfile(repo_root: Path) -> Optional[str]:
    env_path = repo_root / ".env"
    if not env_path.exists():
        return None
    for line in env_path.read_text().splitlines():
        if line.strip().startswith("HUGGINGFACE_TOKEN="):
            return line.split("=", 1)[1].strip()
        if line.strip().startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip()
        if line.strip().startswith("HUGGINGFACE_HUB_TOKEN="):
            return line.split("=", 1)[1].strip()
    return None

def _ensure_hf_auth(repo_root: Path) -> Optional[str]:
    """Resolve and activate HF auth from env or .env, returns token if found."""
    token = (
        _get_env_var("HUGGINGFACE_HUB_TOKEN")
        or _get_env_var("HF_TOKEN")
        or _get_env_var("HUGGINGFACE_TOKEN")
        or _read_hf_token_from_envfile(repo_root)
    )
    if token:
        # Normalize env for downstream libs
        os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", token)
        os.environ.setdefault("HF_TOKEN", token)
        try:
            from huggingface_hub import login
            login(token=token, add_to_git_credential=False, write_permission=False)
        except Exception:
            pass
    return token

# Add HunyuanWorld to path
REPO_ROOT = Path(__file__).parent.parent
HUNYUAN_PATH = REPO_ROOT / "external" / "HunyuanWorld-1.0"
sys.path.insert(0, str(HUNYUAN_PATH))

try:
    # Prefer package if available (pip installed)
    from hunyuanworld import Text2PanoramaPipelines, Image2PanoramaPipelines
    from hunyuanworld.AngelSlim.gemm_quantization_processor import FluxFp8GeMMProcessor
    from hunyuanworld.AngelSlim.attention_quantization_processor import FluxFp8AttnProcessor2_0
    HUNYUAN_AVAILABLE = True
    WORLD_BACKEND = "hunyuanworld"
except ImportError:
    try:
        # Fallback to vendored local module
        from hy3dworld import Text2PanoramaPipelines, Image2PanoramaPipelines
        from hy3dworld.AngelSlim.gemm_quantization_processor import FluxFp8GeMMProcessor
        from hy3dworld.AngelSlim.attention_quantization_processor import FluxFp8AttnProcessor2_0
        HUNYUAN_AVAILABLE = True
        WORLD_BACKEND = "hy3dworld"
    except ImportError as e:
        HUNYUAN_AVAILABLE = False
        IMPORT_ERROR = str(e)


class HunyuanWorldRunner:
    """
    Simple adapter for HunyuanWorld-1.0 generation
    Supports both panorama generation and world scene creation
    """
    
    def __init__(self, 
                 lite_mode: bool = True, 
                 device: str = "cuda",
                 enable_cpu_offload: bool = True):
        """
        Initialize HunyuanWorld runner
        
        Args:
            lite_mode: Use quantized version for consumer GPUs
            device: Device to use (cuda/cpu)
            enable_cpu_offload: Enable CPU offloading to save VRAM
        """
        if not HUNYUAN_AVAILABLE:
            raise RuntimeError(f"HunyuanWorld not available: {IMPORT_ERROR}")
            
        # Fallback to CPU if CUDA not available
        if device == "cuda" and not torch.cuda.is_available():
            print("⚠️  CUDA not available in this environment; falling back to CPU.")
            device = "cpu"
        self.device = device
        self.lite_mode = lite_mode
        self.enable_cpu_offload = enable_cpu_offload
        
        # Pipelines will be loaded lazily
        self.text_pipe = None
        self.image_pipe = None
        self.world_composer = None
        
    def load_text2panorama(self):
        """Load text-to-panorama pipeline"""
        if self.text_pipe is None:
            print("🔄 Loading Text2Panorama pipeline...")
            # Base FLUX model + HunyuanWorld LoRA, mirroring upstream demo
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            # Ensure HF auth
            hf_token = _ensure_hf_auth(REPO_ROOT)
            self.text_pipe = Text2PanoramaPipelines.from_pretrained(
                "black-forest-labs/FLUX.1-dev",
                torch_dtype=dtype,
                token=hf_token,
            )
            # Load LoRA and fuse
            try:
                self.text_pipe.load_lora_weights(
                    "tencent/HunyuanWorld-1",
                    subfolder="HunyuanWorld-PanoDiT-Text",
                    weight_name="lora.safetensors",
                    torch_dtype=dtype,
                    token=hf_token,
                )
                self.text_pipe.fuse_lora()
                self.text_pipe.unload_lora_weights()
            except Exception as e:
                print(f"⚠️  Failed to load HunyuanWorld LoRA: {e}")
            
            if self.lite_mode and self.device == "cuda":
                # Enable quantization for lite mode
                self.text_pipe.transformer.set_attn_processor(FluxFp8AttnProcessor2_0())
                FluxFp8GeMMProcessor(self.text_pipe.transformer)
                
            if self.enable_cpu_offload:
                self.text_pipe.enable_model_cpu_offload()
                self.text_pipe.enable_vae_tiling()
                
        return self.text_pipe
    
    def load_image2panorama(self):
        """Load image-to-panorama pipeline"""
        if self.image_pipe is None:
            print("🔄 Loading Image2Panorama pipeline...")
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            hf_token = _ensure_hf_auth(REPO_ROOT)
            self.image_pipe = Image2PanoramaPipelines.from_pretrained(
                "black-forest-labs/FLUX.1-Fill-dev",
                torch_dtype=dtype,
                token=hf_token,
            )
            try:
                self.image_pipe.load_lora_weights(
                    "tencent/HunyuanWorld-1",
                    subfolder="HunyuanWorld-PanoDiT-Image",
                    weight_name="lora.safetensors",
                    torch_dtype=dtype,
                    token=hf_token,
                )
                self.image_pipe.fuse_lora()
                self.image_pipe.unload_lora_weights()
            except Exception as e:
                print(f"⚠️  Failed to load HunyuanWorld LoRA (image): {e}")
            
            if self.enable_cpu_offload:
                self.image_pipe.enable_model_cpu_offload()
                self.image_pipe.enable_vae_tiling()
                
        return self.image_pipe
    
    def load_world_composer(self):
        """Load world composition pipeline"""
        if self.world_composer is None:
            print("🔄 Loading WorldComposer...")
            if WORLD_BACKEND == "hunyuanworld":
                from hunyuanworld import WorldComposer
            else:
                from hy3dworld import WorldComposer
            self.world_composer = WorldComposer()
        return self.world_composer
    
    def text_to_panorama(self, 
                        prompt: str,
                        width: int = 512,
                        height: int = 256, 
                        num_inference_steps: int = 12,
                        guidance_scale: float = 3.5,
                        seed: Optional[int] = None) -> Image.Image:
        """
        Generate panorama from text prompt
        
        Args:
            prompt: Text description
            width: Image width (default 1024)
            height: Image height (default 512) 
            num_inference_steps: Number of diffusion steps
            guidance_scale: Guidance scale
            seed: Random seed for reproducibility
            
        Returns:
            Generated panorama image
        """
        pipe = self.load_text2panorama()
        
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
            
        print(f"🎨 Generating panorama from text: '{prompt}'")
        
        try:
            with torch.inference_mode():
                result = pipe(
                    prompt=prompt,
                    width=width,
                    height=height,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                    max_sequence_length=256,
                )
            return result.images[0]
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                print("⚠️  CUDA OOM; retrying on CPU with smaller settings...")
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                # Switch to CPU and reload pipe
                self.device = "cpu"
                self.text_pipe = None
                pipe = self.load_text2panorama()
                with torch.inference_mode():
                    result = pipe(
                        prompt=prompt,
                        width=min(384, width),
                        height=min(192, height),
                        num_inference_steps=min(8, num_inference_steps),
                        guidance_scale=guidance_scale,
                        generator=None,
                        max_sequence_length=128,
                    )
                return result.images[0]
            raise
    
    def image_to_panorama(self,
                         image_path: str,
                         prompt: str = "",
                         width: int = 1024,
                         height: int = 512,
                         num_inference_steps: int = 50,
                         guidance_scale: float = 7.5,
                         seed: Optional[int] = None) -> Image.Image:
        """
        Generate panorama from input image
        
        Args:
            image_path: Path to input image
            prompt: Optional text prompt for guidance
            width: Image width  
            height: Image height
            num_inference_steps: Number of diffusion steps
            guidance_scale: Guidance scale
            seed: Random seed
            
        Returns:
            Generated panorama image
        """
        pipe = self.load_image2panorama()
        
        input_image = Image.open(image_path).convert("RGB")
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
            
        print(f"🖼️  Generating panorama from image: {image_path}")
        if prompt:
            print(f"📝 With prompt: '{prompt}'")
        
        with torch.inference_mode():
            result = pipe(
                image=input_image,
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator
            )
            
        return result.images[0]
    
    def panorama_to_world(self,
                         panorama_path: str,
                         labels_fg1: Optional[List[str]] = None,
                         labels_fg2: Optional[List[str]] = None,
                         classes: str = "outdoor",
                         output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate 3D world from panorama image
        
        Args:
            panorama_path: Path to panorama image
            labels_fg1: Foreground layer 1 object labels
            labels_fg2: Foreground layer 2 object labels  
            classes: Scene class (indoor/outdoor)
            output_path: Directory to save outputs
            
        Returns:
            Dictionary with paths to generated assets
        """
        composer = self.load_world_composer()
        
        if labels_fg1 is None:
            labels_fg1 = []
        if labels_fg2 is None:
            labels_fg2 = []
            
        print(f"🌍 Creating 3D world from panorama: {panorama_path}")
        print(f"🎯 FG1 objects: {labels_fg1}")
        print(f"🎯 FG2 objects: {labels_fg2}")
        print(f"🏠 Scene class: {classes}")
        
        # Create output directory
        if output_path:
            os.makedirs(output_path, exist_ok=True)
        else:
            output_path = "world_output"
            
        try:
            # Prepare minimal inputs for world composition
            full_img = Image.open(panorama_path).convert("RGB")
            separate_pano = {
                "full_img": full_img,
                "no_fg1_img": None,
                "no_fg2_img": None,
                "sky_img": None,
                "fg1_mask": None,
                "fg2_mask": None,
                "sky_mask": None,
            }
            fg_bboxes = {
                "fg1_bbox": None,
                "fg2_bbox": None,
            }
            results = composer.generate_world(
                separate_pano=separate_pano,
                fg_bboxes=fg_bboxes,
                world_type=["mesh"],
            )
            # Export meshes as PLY and optional Draco
            mesh_dir = os.path.join(output_path, "mesh")
            os.makedirs(mesh_dir, exist_ok=True)
            exports: Dict[str, Any] = {"layers": []}
            try:
                import open3d as o3d  # local import
                combined = None
                for idx, item in enumerate(results):
                    mesh = item.get("mesh")
                    if mesh is None:
                        continue
                    layer_type = item.get("type", f"layer{idx}")
                    ply_path = os.path.join(mesh_dir, f"world_{idx:02d}_{layer_type}.ply")
                    o3d.io.write_triangle_mesh(ply_path, mesh)
                    exports["layers"].append({"type": layer_type, "ply": ply_path})
                    combined = mesh if combined is None else (combined + mesh)
                if combined is not None:
                    combined_ply = os.path.join(output_path, "world_combined.ply")
                    o3d.io.write_triangle_mesh(combined_ply, combined)
                    exports["combined_ply"] = combined_ply
            except Exception as e:
                print(f"⚠️  Mesh export skipped: {e}")

            # Draco compress the combined mesh if available
            try:
                combined_ply = exports.get("combined_ply")
                if combined_ply:
                    drc_path = os.path.join(output_path, "world_combined.drc")
                    try:
                        from hy3dworld.utils import process_file as draco_export
                    except Exception:
                        from hunyuanworld.utils import process_file as draco_export
                    draco_export(combined_ply, drc_path)
                    exports["combined_drc"] = drc_path
            except Exception as e:
                print(f"⚠️  Draco export failed: {e}")

            return {
                "success": True,
                "output_path": output_path,
                "assets": exports,
            }
            
        except Exception as e:
            print(f"❌ Error generating world: {e}")
            return {
                "success": False,
                "error": str(e),
                "output_path": output_path
            }
    
    def generate_complete_world(self,
                               prompt: Optional[str] = None,
                               image_path: Optional[str] = None,
                               labels_fg1: Optional[List[str]] = None,
                               labels_fg2: Optional[List[str]] = None,
                               classes: str = "outdoor",
                               output_path: str = "world_output",
                               seed: Optional[int] = None,
                               skip_world: bool = False) -> Dict[str, Any]:
        """
        Complete pipeline: prompt/image -> panorama -> 3D world
        
        Args:
            prompt: Text prompt (if no image_path provided)
            image_path: Input image path (takes priority over prompt)
            labels_fg1: Foreground layer 1 objects
            labels_fg2: Foreground layer 2 objects
            classes: Scene class
            output_path: Output directory
            seed: Random seed
            
        Returns:
            Dictionary with generation results and asset paths
        """
        os.makedirs(output_path, exist_ok=True)
        
        # Step 1: Generate panorama
        if image_path:
            panorama = self.image_to_panorama(image_path, prompt or "", seed=seed)
        elif prompt:
            panorama = self.text_to_panorama(prompt, seed=seed)
        else:
            raise ValueError("Either prompt or image_path must be provided")
            
        # Save panorama
        panorama_path = os.path.join(output_path, "panorama.png")
        panorama.save(panorama_path)
        print(f"💾 Saved panorama: {panorama_path}")
        
        # Step 2: Generate 3D world (optional)
        if skip_world:
            world_result = {"success": False, "skipped": True, "output_path": output_path}
        else:
            world_result = self.panorama_to_world(
                panorama_path=panorama_path,
                labels_fg1=labels_fg1,
                labels_fg2=labels_fg2,
                classes=classes,
                output_path=output_path
            )
        
        result = {
            "panorama_path": panorama_path,
            "world_result": world_result,
            "output_path": output_path
        }
        
        # Save manifest
        manifest_path = os.path.join(output_path, "generation_manifest.json")
        with open(manifest_path, 'w') as f:
            json.dump(result, f, indent=2, default=str)
            
        return result


def main():
    parser = argparse.ArgumentParser(description="HunyuanWorld-1.0 Runner")
    parser.add_argument("--prompt", type=str, help="Text prompt for generation")
    parser.add_argument("--image_path", type=str, help="Input image path")
    parser.add_argument("--labels_fg1", nargs="*", default=[], help="Foreground layer 1 objects")
    parser.add_argument("--labels_fg2", nargs="*", default=[], help="Foreground layer 2 objects") 
    parser.add_argument("--classes", type=str, default="outdoor", choices=["indoor", "outdoor"], help="Scene class")
    parser.add_argument("--out", type=str, default="artifacts/hunyuan/world_output", help="Output directory")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--lite", action="store_true", help="Use lite quantized mode")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--skip_world", action="store_true", help="Skip 3D world composition step (panorama only)")
    
    args = parser.parse_args()
    
    if not HUNYUAN_AVAILABLE:
        print(f"❌ HunyuanWorld not available: {IMPORT_ERROR}")
        print("💡 Run: scripts/hunyuan_setup.sh")
        sys.exit(1)
    
    if not args.prompt and not args.image_path:
        print("❌ Either --prompt or --image_path must be provided")
        sys.exit(1)
        
    # Initialize runner
    runner = HunyuanWorldRunner(
        lite_mode=args.lite,
        device=args.device,
        enable_cpu_offload=True
    )
    
    try:
        # Generate world
        result = runner.generate_complete_world(
            prompt=args.prompt,
            image_path=args.image_path,
            labels_fg1=args.labels_fg1,
            labels_fg2=args.labels_fg2,
            classes=args.classes,
            output_path=args.out,
            seed=args.seed,
            skip_world=args.skip_world
        )
        
        print(f"✅ Generation completed!")
        print(f"📁 Output: {result['output_path']}")
        print(f"🖼️  Panorama: {result['panorama_path']}")
        
        if result['world_result']['success']:
            print(f"🌍 World generation: SUCCESS")
        else:
            print(f"❌ World generation failed: {result['world_result'].get('error', 'Unknown error')}")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
