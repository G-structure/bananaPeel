# HunyuanWorld Interactive Demo + BananaPeel Privacy Research

This repository contains two complementary projects:

1. **🌍 HunyuanWorld Interactive Demo** - Immersive 3D world generation from text and images
2. **🛡️ BananaPeel Privacy Research** - Identity protection against image manipulation models

## 🚀 Quick Start

### HunyuanWorld Interactive Demo

Generate immersive 3D worlds using Tencent's HunyuanWorld-1.0 with integrated Nano-Banana reference generation:

#### Web UI (Recommended)
```bash
# Launch immersive web interface with 3D viewer
./scripts/launch_webui.sh
# Open http://127.0.0.1:8000 in your browser
```

#### Gradio UI (Alternative)
```bash
# Launch traditional form-based interface  
uv run python -m banana_peel.ui --mode world
```

#### Command Line
```bash
# Direct HunyuanWorld generation
uv run python adapters/hunyuan_world_runner.py --prompt "cozy studio" --out artifacts/world_001

# Nano-Banana reference generation
uv run python scripts/nano_banana_smoke.py --prompt "futuristic room" --out artifacts/ref_001.png
```

### BananaPeel Privacy Research

Develop and test privacy defenses against identity manipulation:

```bash
# Launch privacy research UI
uv run python -m banana_peel.ui --mode cloak

# Command-line cloaking
uv run python -m banana_peel.cloaker --in image.png --out cloaked.png --mode dct --profile robust

# Evaluation harness
uv run python -m banana_peel.eval_harness_gemini --images assets/images --out results/
```

## 🏗️ Architecture

### HunyuanWorld Demo Pipeline
```
Text/Image Input → Nano-Banana Reference → HunyuanWorld 3D Scene → Interactive Viewer
```

**Components:**
- `backend/main.py` - FastAPI server for web UI
- `webui/index.html` - Interactive web interface with 3D viewer
- `adapters/hunyuan_world_runner.py` - HunyuanWorld Python API wrapper
- `scripts/nano_banana_smoke.py` - Gemini 2.5 Flash Image integration
- `external/HunyuanWorld-1.0/` - Vendored HunyuanWorld repository (patched with message bridge)

### BananaPeel Privacy Research
```
Original Image → Privacy Cloak → Protected Image → Evaluation → Metrics
```

**Components:**
- `banana_peel/cloaker.py` - Dual-head privacy defense system
- `banana_peel/losses.py` - Latent variance + attention early-step losses  
- `banana_peel/hooks.py` - Transformer attention instrumentation
- `banana_peel/metrics.py` - LPIPS and InsightFace evaluation
- `banana_peel/eval_harness_gemini.py` - Black-box evaluation harness

## 📦 Installation

### Core Dependencies
```bash
uv sync  # Install base dependencies
```

### Optional Components
```bash
uv sync --extra webui     # Web UI dependencies (FastAPI, uvicorn)
uv sync --extra hunyuan  # 3D processing dependencies (open3d, trimesh)
```

### Full HunyuanWorld Setup
```bash
./scripts/hunyuan_setup.sh  # Download models and configure environment
export HUGGINGFACE_TOKEN=your_token_here
```

### API Keys (Optional)
```bash
# For real Nano-Banana generation (otherwise uses mock mode)
export GEMINI_API_KEY=your_gemini_key_here

# For Hugging Face model downloads
export HUGGINGFACE_TOKEN=your_hf_token_here  
```

## 🌍 HunyuanWorld Features

- **Text-to-World**: Generate 3D environments from natural language descriptions
- **Image-to-World**: Use reference images to guide world generation  
- **Panoramic Proxy**: Creates 360° immersive experiences
- **Mesh Export**: Compatible with standard 3D pipelines (GLB, PLY, OBJ)
- **Interactive Objects**: Disentangled object representations
- **Mock Mode**: Full demo capabilities without API credentials
- **Web Viewer**: Embedded 3D viewer with real-time loading

## 🛡️ BananaPeel Privacy Features

- **Dual-Head Defense**: Latent variance + attention early-step losses
- **EOT Robustness**: JPEG/resize/crop/color/mask variations
- **Black-Box Evaluation**: Works against unknown model architectures
- **Identity Protection**: Reduces identity transfer while preserving visual fidelity
- **Metrics**: LPIPS (visual similarity) + InsightFace (identity similarity)
- **Parameterizations**: Pixel L∞ and DCT high-frequency domains

## 📁 Project Structure

```
├── 🌍 HunyuanWorld Demo
│   ├── backend/main.py              # FastAPI web server
│   ├── webui/index.html            # Interactive web interface  
│   ├── adapters/hunyuan_world_runner.py  # HunyuanWorld API wrapper
│   ├── scripts/nano_banana_smoke.py      # Nano-Banana integration
│   ├── scripts/launch_webui.sh           # Web UI launcher
│   └── external/HunyuanWorld-1.0/        # Vendored HunyuanWorld (patched)
│
├── 🛡️ BananaPeel Privacy Research  
│   ├── banana_peel/
│   │   ├── cloaker.py              # Main privacy defense system
│   │   ├── losses.py               # Dual-head loss functions
│   │   ├── hooks.py                # Attention instrumentation
│   │   ├── metrics.py              # Evaluation metrics
│   │   ├── eval_harness_gemini.py  # Black-box evaluation
│   │   └── ui.py                   # Gradio interfaces
│   │
├── 📊 Shared Components
│   ├── assets/                     # Test images and prompts
│   ├── artifacts/                  # Generated outputs
│   ├── tests/                      # Unit tests
│   └── scripts/                    # Utility scripts
│
└── 📝 Documentation
    ├── AGENTS.md                   # Development goals and constraints
    ├── plan.md                     # Implementation roadmap
    ├── deepreach.md               # Literature and methodology
    └── start.md                   # Getting started guide
```

## 🔧 Development

### Testing
```bash
# Run test suite
uv run pytest

# Individual component tests
uv run python scripts/quick_sanity.py     # Basic functionality
uv run python scripts/metrics_sanity.py  # Metrics validation
uv run python scripts/pixart_sanity.py   # Attention hooks
```

### Evaluation
```bash
# Privacy evaluation with mock edits
uv run python -m banana_peel.eval_harness_gemini --images assets/images --out results/

# Real API evaluation (requires GEMINI_API_KEY)
just gemini-smoke

# Custom model evaluation
just eval-model custom_model_name
```

### Make Targets (BananaPeel Legacy)
```bash
make venv     # Create environment
make sanity   # Sanity checks
make cloak    # Cloak test image
make eval     # Run evaluation
make ui       # Launch UI
```

## 🚀 Usage Examples

### Generate 3D World from Text
```python
from adapters.hunyuan_world_runner import HunyuanWorldRunner

runner = HunyuanWorldRunner(lite_mode=True)
result = runner.generate_complete_world(
    prompt="cozy studio with warm lighting",
    output_path="my_world/"
)
```

### Apply Privacy Protection  
```python
from banana_peel.cloaker import cloak_image
from PIL import Image

image = Image.open("portrait.jpg")
config = {"mode": "dct", "profile": "robust", "eps": 0.0235}
protected_image, manifest = cloak_image(image, config)
```

### Web UI Integration
```javascript
// Send world generation request
const response = await fetch('/api/generate', {
    method: 'POST', 
    body: formData
});

// Load generated world in 3D viewer
viewer.contentWindow.postMessage({
    type: 'load-world',
    url: result.artifact_url
}, window.location.origin);
```

## 📖 Additional Documentation

- **[AGENTS.md](AGENTS.md)** - Development goals, constraints, and technical priors
- **[plan.md](plan.md)** - Implementation roadmap and task tracking  
- **[deepreach.md](deepreach.md)** - Literature review and methodology
- **[start.md](start.md)** - Quick start guide and command reference

## 🤝 Contributing

This repository supports both collaborative 3D content creation (HunyuanWorld) and privacy research (BananaPeel). Code is shared between projects to minimize duplication while keeping concerns separated.

## 📄 License

Components are licensed according to their source:
- HunyuanWorld-1.0: Tencent Hunyuan Community License
- BananaPeel: Research use
- Integration code: MIT-style permissive license

## 🙏 Acknowledgments

- **Tencent Hunyuan Team** for HunyuanWorld-1.0
- **Google** for Gemini 2.5 Flash Image API access
- **Research Community** for privacy and adversarial ML foundations