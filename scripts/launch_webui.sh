#!/bin/bash
# Launch BananaPeel Web UI

echo "🚀 Launching BananaPeel × HunyuanWorld Web UI..."

# Check if we're in the right directory
if [[ ! -f "backend/main.py" ]]; then
    echo "❌ Error: backend/main.py not found. Please run this from the project root."
    exit 1
fi

echo "📦 Installing web UI dependencies..."
uv sync --extra webui

echo "🌐 Starting FastAPI server..."
echo "   Frontend: http://127.0.0.1:8000/"
echo "   API docs: http://127.0.0.1:8000/docs"
echo ""
echo "💡 Tip: Set GEMINI_API_KEY for real Nano-Banana generation"
echo "💡 Tip: Run ./scripts/hunyuan_setup.sh for full HunyuanWorld support"
echo ""

# Launch the FastAPI server
uv run fastapi dev backend/main.py --host 127.0.0.1 --port 8000