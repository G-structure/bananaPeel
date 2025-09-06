#!/usr/bin/env python3
"""
Nano-Banana Hackathon Kit Smoke Test
Simple test script for Google Gemini 2.5 Flash Image generation
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional
import json
from PIL import Image
import time

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    try:
        # Alternative import path
        from google import genai
        GEMINI_AVAILABLE = True
    except ImportError:
        GEMINI_AVAILABLE = False


def setup_gemini_client():
    """Setup and authenticate Gemini client"""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "API key not found. Set GEMINI_API_KEY or GOOGLE_API_KEY environment variable.\n"
            "Get your API key from: https://aistudio.google.com/app/apikey"
        )
    
    genai.configure(api_key=api_key)
    return genai


def generate_image_with_gemini(prompt: str, 
                              output_path: str,
                              model_name: str = "gemini-2.5-flash",
                              seed: Optional[int] = None) -> dict:
    """
    Generate image using Gemini 2.5 Flash Image
    
    Args:
        prompt: Text prompt for image generation
        output_path: Path to save generated image
        model_name: Gemini model name  
        seed: Random seed (if supported)
        
    Returns:
        Dictionary with generation results
    """
    if not GEMINI_AVAILABLE:
        raise RuntimeError("google-generativeai not available. Install with: uv add google-generativeai")
    
    client = setup_gemini_client()
    
    try:
        print(f"🎨 Generating image with {model_name}...")
        print(f"📝 Prompt: '{prompt}'")
        
        # Note: This is a placeholder implementation as the exact API for image generation
        # with Gemini 2.5 Flash may differ. Update based on actual Nano-Banana Hackathon Kit docs
        
        model = client.GenerativeModel(model_name)
        
        # Generate content - exact API may vary
        response = model.generate_content([
            f"Generate an image: {prompt}",
            # Add any specific image generation parameters here
        ])
        
        # Extract image data - this will need adjustment based on actual API
        if hasattr(response, 'image'):
            image = response.image
        elif hasattr(response, 'parts'):
            # Handle multi-part response
            image_part = None
            for part in response.parts:
                if hasattr(part, 'inline_data') and part.inline_data.mime_type.startswith('image/'):
                    image_part = part
                    break
            if image_part:
                # Convert from base64 or bytes to PIL Image
                from io import BytesIO
                import base64
                image_data = base64.b64decode(image_part.inline_data.data)
                image = Image.open(BytesIO(image_data))
            else:
                raise ValueError("No image found in response")
        else:
            # Fallback - may need to extract differently based on actual API
            raise ValueError("Image extraction method needs implementation for actual Nano-Banana API")
        
        # Save image
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        image.save(output_path)
        
        return {
            "success": True,
            "output_path": output_path,
            "prompt": prompt,
            "model": model_name,
            "seed": seed,
            "size": image.size,
            "timestamp": time.time()
        }
        
    except Exception as e:
        print(f"❌ Generation failed: {e}")
        return {
            "success": False,
            "error": str(e),
            "prompt": prompt,
            "model": model_name,
            "timestamp": time.time()
        }


def mock_generate_image(prompt: str, output_path: str, **kwargs) -> dict:
    """
    Mock image generation for testing without API access
    Creates a simple placeholder image
    """
    print(f"🎭 MOCK MODE: Generating placeholder for '{prompt}'")
    
    # Create a simple placeholder image
    from PIL import Image, ImageDraw, ImageFont
    
    width, height = 512, 512
    image = Image.new('RGB', (width, height), color='lightblue')
    draw = ImageDraw.Draw(image)
    
    # Add text to indicate mock generation
    try:
        # Try to use a simple font
        font = ImageFont.load_default()
    except:
        font = None
    
    text_lines = [
        "MOCK NANO-BANANA",
        f"Prompt: {prompt[:30]}{'...' if len(prompt) > 30 else ''}",
        "Replace with real API"
    ]
    
    y_offset = height // 2 - 30
    for line in text_lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        text_width = bbox[2] - bbox[0]
        x = (width - text_width) // 2
        draw.text((x, y_offset), line, fill='navy', font=font)
        y_offset += 20
    
    # Save image
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    image.save(output_path)
    
    return {
        "success": True,
        "output_path": output_path,
        "prompt": prompt,
        "model": "mock-nano-banana",
        "size": (width, height),
        "timestamp": time.time(),
        "mock": True
    }


def main():
    parser = argparse.ArgumentParser(description="Nano-Banana Hackathon Kit Smoke Test")
    parser.add_argument("--prompt", type=str, 
                       default="isometric room with skylight",
                       help="Text prompt for image generation")
    parser.add_argument("--out", type=str,
                       default="artifacts/nano_banana/img_001.png", 
                       help="Output image path")
    parser.add_argument("--model", type=str,
                       default="gemini-2.5-flash",
                       help="Gemini model name")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--mock", action="store_true", 
                       help="Use mock generation (no API call)")
    
    args = parser.parse_args()
    
    print(f"🍌 Nano-Banana Smoke Test")
    print(f"📝 Prompt: '{args.prompt}'")
    print(f"💾 Output: {args.out}")
    
    if args.mock or not GEMINI_AVAILABLE:
        if not GEMINI_AVAILABLE:
            print("⚠️  google-generativeai not available, using mock mode")
        result = mock_generate_image(args.prompt, args.out, seed=args.seed)
    else:
        result = generate_image_with_gemini(
            prompt=args.prompt,
            output_path=args.out,
            model_name=args.model,
            seed=args.seed
        )
    
    # Save results manifest
    manifest_path = args.out.replace('.png', '_manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    if result["success"]:
        print(f"✅ Generation completed!")
        print(f"🖼️  Image: {result['output_path']}")
        print(f"📄 Manifest: {manifest_path}")
        if result.get("mock"):
            print("🎭 This was a mock generation. Set up real API credentials for actual Nano-Banana generation.")
    else:
        print(f"❌ Generation failed: {result.get('error', 'Unknown error')}")
        sys.exit(1)


if __name__ == "__main__":
    main()