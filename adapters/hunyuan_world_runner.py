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

# Add HunyuanWorld to path
REPO_ROOT = Path(__file__).parent.parent
HUNYUAN_PATH = REPO_ROOT / "external" / "HunyuanWorld-1.0"
sys.path.insert(0, str(HUNYUAN_PATH))

try:
    from hy3dworld import LayerDecomposition, WorldComposer
    from hy3dworld import Text2PanoramaPipelines, Image2PanoramaPipelines
    from hy3dworld.utils import process_file
    from hy3dworld.AngelSlim.gemm_quantization_processor import FluxFp8GeMMProcessor
    from hy3dworld.AngelSlim.attention_quantization_processor import FluxFp8AttnProcessor2_0
    HUNYUAN_AVAILABLE = True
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
            self.text_pipe = Text2PanoramaPipelines.from_pretrained(
                "tencent/HunyuanWorld-1",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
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
            self.image_pipe = Image2PanoramaPipelines.from_pretrained(
                "tencent/HunyuanWorld-1",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            if self.enable_cpu_offload:
                self.image_pipe.enable_model_cpu_offload()
                self.image_pipe.enable_vae_tiling()
                
        return self.image_pipe
    
    def load_world_composer(self):
        """Load world composition pipeline"""
        if self.world_composer is None:
            print("🔄 Loading WorldComposer...")
            self.world_composer = WorldComposer()
        return self.world_composer
    
    def text_to_panorama(self, 
                        prompt: str,
                        width: int = 1024,
                        height: int = 512, 
                        num_inference_steps: int = 50,
                        guidance_scale: float = 7.5,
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
        
        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator
            )
            
        return result.images[0]
    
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
            # Process with WorldComposer
            results = composer.generate_world(
                panorama_path=panorama_path,
                labels_fg1=labels_fg1,
                labels_fg2=labels_fg2,
                classes=classes,
                output_path=output_path
            )
            
            return {
                "success": True,
                "output_path": output_path,
                "assets": results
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
                               seed: Optional[int] = None) -> Dict[str, Any]:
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
        
        # Step 2: Generate 3D world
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
            seed=args.seed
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