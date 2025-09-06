#!/bin/bash
# Launch HunyuanWorld Web UI

echo "🚀 Launching HunyuanWorld Interactive Web UI..."

# Check if we're in the right directory
if [[ ! -f "backend/main.py" ]]; then
    echo "❌ Error: backend/main.py not found. Please run this from the project root."
    exit 1
fi

echo "📦 Checking web UI dependencies..."
# Keep uv cache inside the repo to work in sandboxed environments
export UV_CACHE_DIR="${UV_CACHE_DIR:-.uv-cache}"

# If deps are present, skip sync to avoid network/cache permission issues
if .venv/bin/python - <<'PY'
try:
    import fastapi, uvicorn, multipart  # type: ignore
    print('OK')
except Exception:
    print('MISS')
PY
then
  echo "✅ Dependencies present; skipping uv sync"
else
  echo "📦 Installing web UI dependencies via uv sync..."
  uv sync --extra webui || { echo "❌ uv sync failed"; exit 1; }
fi

echo "🌐 Starting FastAPI server..."
echo "   Frontend: http://100.98.199.38:8847/"
echo "   API docs: http://100.98.199.38:8847/docs"
echo ""
echo "💡 Tip: Set GEMINI_API_KEY for real Nano-Banana generation"
echo "💡 Tip: Run ./scripts/hunyuan_setup.sh for full HunyuanWorld support"
echo ""

# Launch the FastAPI server without `uv run` to avoid network/build requirements
if command -v .venv/bin/uvicorn >/dev/null 2>&1; then
  .venv/bin/uvicorn backend.main:app --host 100.98.199.38 --port 8847 --reload
else
  # Fallback: use python entrypoint (uses uvicorn under the hood)
  HOST=100.98.199.38 PORT=8847 .venv/bin/python backend/main.py
fi
