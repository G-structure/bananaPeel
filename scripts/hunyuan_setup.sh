#!/bin/bash
# HunyuanWorld-1.0 Setup Script for BananaPeel Hackathon

set -e  # Exit on any error

echo "🌍 Setting up HunyuanWorld-1.0 for BananaPeel..."

# Check if we're in the right directory
if [[ ! -d "external/HunyuanWorld-1.0" ]]; then
    echo "❌ Error: external/HunyuanWorld-1.0 directory not found. Please run this from the project root."
    exit 1
fi

cd external/HunyuanWorld-1.0

echo "📦 Installing Real-ESRGAN..."
if [[ ! -d "Real-ESRGAN" ]]; then
    git clone https://github.com/xinntao/Real-ESRGAN.git
    cd Real-ESRGAN
    # Install Real-ESRGAN dependencies via uv (avoiding pip issues)
    cd ../../..
    uv add basicsr facexlib gfpgan realesrgan --optional hunyuan
    cd external/HunyuanWorld-1.0/Real-ESRGAN
    # Skip setup.py develop as it has pip dependency issues
    echo "✅ Real-ESRGAN dependencies installed via uv"
    cd ..
fi

echo "🎯 Installing ZIM (Anything)..."
if [[ ! -d "ZIM" ]]; then
    git clone https://github.com/naver-ai/ZIM.git
    cd ZIM
    # Install ZIM dependencies without pip
    cd ../../..
    uv add segment-anything onnx onnxruntime --optional hunyuan  
    cd external/HunyuanWorld-1.0/ZIM
    echo "✅ ZIM dependencies installed via uv"
    cd ..
    
    # Download ZIM checkpoints
    mkdir -p zim_vit_l_2092
    cd zim_vit_l_2092
    if [[ ! -f "encoder.onnx" ]]; then
        wget https://huggingface.co/naver-iv/zim-anything-vitl/resolve/main/zim_vit_l_2092/encoder.onnx
    fi
    if [[ ! -f "decoder.onnx" ]]; then
        wget https://huggingface.co/naver-iv/zim-anything-vitl/resolve/main/zim_vit_l_2092/decoder.onnx
    fi
    cd ..
fi

## MoGe install moved to project root section below

echo "🔧 Setting up Draco (for mesh export - optional)..."
if ! command -v draco_encoder &> /dev/null; then
    echo "⚠️  Draco not found. Installing..."
    if [[ ! -d "draco" ]]; then
        git clone https://github.com/google/draco.git
        cd draco
        mkdir -p build
        cd build
        cmake ..
        make
        # Note: sudo make install would need elevated permissions
        echo "📝 Note: Run 'sudo make install' manually in external/HunyuanWorld-1.0/draco/build/ for Draco mesh export support"
        cd ../..
    fi
else
    echo "✅ Draco already installed"
fi

echo "🔑 Setting up HuggingFace authentication..."
if [[ -n "${HUGGINGFACE_TOKEN}" ]]; then
    echo "✅ HUGGINGFACE_TOKEN is set"
else
    echo "⚠️  HUGGINGFACE_TOKEN not set. Set it for HuggingFace model downloads:"
    echo "    export HUGGINGFACE_TOKEN=your_token_here"
fi

echo "📋 Adding HunyuanWorld dependencies to main project..."
cd ../..
uv add open3d==0.19.0 basicsr facexlib gfpgan realesrgan trimesh torch torchvision transformers diffusers sentencepiece peft --optional hunyuan
# Ensure extras are installed in the local environment
uv sync --extra hunyuan

echo "✅ HunyuanWorld-1.0 setup completed!"
echo ""
echo "🚀 Next steps:"
echo "   1. Set HUGGINGFACE_TOKEN if not already set"
echo "   2. Run smoke test: uv run python adapters/hunyuan_world_runner.py --prompt 'cozy studio' --out artifacts/hunyuan/scene_001"
echo ""
