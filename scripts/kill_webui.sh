#!/bin/bash
# Kill HunyuanWorld Web UI Server

echo "🛑 Stopping HunyuanWorld Web UI server..."

# Method 1: Kill by port (most reliable)
echo "🔍 Looking for processes on port 8847..."
PIDS=$(lsof -ti:8847 2>/dev/null)
if [[ -n "$PIDS" ]]; then
    echo "📍 Found processes on port 8847: $PIDS"
    for PID in $PIDS; do
        echo "🔫 Killing process $PID"
        kill -TERM "$PID" 2>/dev/null || kill -KILL "$PID" 2>/dev/null
    done
    sleep 1
    # Check if still running
    REMAINING=$(lsof -ti:8847 2>/dev/null)
    if [[ -n "$REMAINING" ]]; then
        echo "⚠️  Force killing remaining processes: $REMAINING"
        kill -KILL $REMAINING 2>/dev/null
    fi
else
    echo "ℹ️  No processes found on port 8847"
fi

# Method 2: Kill by process name patterns (backup)
echo "🔍 Looking for FastAPI/uvicorn processes..."
FASTAPI_PIDS=$(pgrep -f "backend.main:app\|uvicorn.*backend\|python.*backend/main.py" 2>/dev/null)
if [[ -n "$FASTAPI_PIDS" ]]; then
    echo "📍 Found FastAPI processes: $FASTAPI_PIDS"
    for PID in $FASTAPI_PIDS; do
        # Get process info
        PROC_INFO=$(ps -p "$PID" -o pid,ppid,cmd --no-headers 2>/dev/null)
        if [[ -n "$PROC_INFO" ]]; then
            echo "🔫 Killing FastAPI process: $PROC_INFO"
            kill -TERM "$PID" 2>/dev/null || kill -KILL "$PID" 2>/dev/null
        fi
    done
else
    echo "ℹ️  No FastAPI processes found"
fi

# Method 3: Kill any python processes running from this directory (careful backup)
CURRENT_DIR=$(pwd)
if [[ "$CURRENT_DIR" == *"nanobanna"* ]]; then
    echo "🔍 Looking for Python processes in nanobanna directory..."
    PYTHON_PIDS=$(pgrep -f "python.*$CURRENT_DIR" 2>/dev/null)
    if [[ -n "$PYTHON_PIDS" ]]; then
        echo "📍 Found Python processes in this directory:"
        for PID in $PYTHON_PIDS; do
            PROC_INFO=$(ps -p "$PID" -o pid,ppid,cmd --no-headers 2>/dev/null)
            if [[ -n "$PROC_INFO" && "$PROC_INFO" == *"backend"* ]]; then
                echo "🔫 Killing: $PROC_INFO"
                kill -TERM "$PID" 2>/dev/null
            else
                echo "⏭️  Skipping (not backend): $PROC_INFO"
            fi
        done
    else
        echo "ℹ️  No Python processes found in this directory"
    fi
fi

# Final verification
sleep 1
FINAL_CHECK=$(lsof -ti:8847 2>/dev/null)
if [[ -n "$FINAL_CHECK" ]]; then
    echo "❌ Warning: Some processes still running on port 8847: $FINAL_CHECK"
    echo "💡 You may need to kill them manually: kill -9 $FINAL_CHECK"
else
    echo "✅ HunyuanWorld Web UI server stopped successfully"
fi

# Show remaining processes that might be related (for debugging)
echo ""
echo "🔍 Remaining processes (for reference):"
ps aux | grep -E "(uvicorn|fastapi|backend|8847)" | grep -v grep | head -5 || echo "No related processes found"