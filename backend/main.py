"""
FastAPI backend for BananaPeel World UI
Integrates Nano-Banana + HunyuanWorld pipeline with web interface
"""

import os
import shutil
import subprocess
import uuid
import glob
import pathlib
from typing import Optional

from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

# Path setup
ROOT = pathlib.Path(__file__).resolve().parents[1]  # Project root
ART = ROOT / "artifacts"
EXT = ROOT / "external" / "HunyuanWorld-1.0"
WEBUI = ROOT / "webui"

# Ensure directories exist
ART.mkdir(exist_ok=True)

app = FastAPI(title="BananaPeel World UI", version="1.0.0")

# Static file mounts
app.mount("/artifacts", StaticFiles(directory=str(ART), html=False), name="artifacts")
app.mount("/external/HunyuanWorld-1.0", StaticFiles(directory=str(EXT), html=True), name="viewer")
app.mount("/", StaticFiles(directory=str(WEBUI), html=True), name="webui")


def run_command(cmd: list[str], env: Optional[dict] = None, cwd: Optional[pathlib.Path] = None) -> str:
    """Run a subprocess command and return stdout"""
    proc = subprocess.run(
        cmd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.STDOUT, 
        cwd=cwd or ROOT, 
        env=env or os.environ.copy(), 
        text=True
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\\n{proc.stdout}")
    return proc.stdout


def pick_artifact(outdir: pathlib.Path) -> pathlib.Path:
    """Find the main 3D artifact in output directory"""
    # Look for common 3D file formats
    extensions = (".glb", ".gltf", ".zip", ".obj", ".ply", ".drc")
    for ext in extensions:
        files = sorted(outdir.rglob(f"*{ext}"))
        if files:
            return files[0]
    
    # Fallback: look for any files that might be 3D assets
    for pattern in ["*.mesh", "*.scene", "*.world"]:
        files = sorted(outdir.rglob(pattern))
        if files:
            return files[0]
            
    raise FileNotFoundError(f"No 3D scene artifact found in {outdir}")


@app.post("/api/generate")
async def generate_world(
    prompt: str = Form("cozy studio with warm lighting"),
    mode: str = Form("text"),  # "text" or "image"
    mock: str = Form("true"),
    lite: str = Form("true"), 
    cloak: str = Form("true"),
    image: Optional[UploadFile] = None
):
    """
    Generate a 3D world from text prompt or image
    Returns URL to the generated 3D artifact
    """
    # Create unique job directory
    job_id = uuid.uuid4().hex[:8]
    outdir = ART / job_id
    outdir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Step 1: Handle image upload and optional cloaking
        img_path = None
        if mode == "image" and image is not None:
            img_path = outdir / f"input_{image.filename or 'image.png'}"
            with open(img_path, "wb") as f:
                content = await image.read()
                f.write(content)
            
            # Apply cloaking if requested
            if cloak.lower() == "true":
                cloaked_path = outdir / f"cloaked_{image.filename or 'image.png'}"
                cloak_cmd = [
                    "uv", "run", "python", "-c",
                    f"""
import sys; sys.path.append('.')
from banana_peel.cloaker import cloak_image
from PIL import Image
import json

img = Image.open('{img_path}')
cfg = {{'mode': 'dct', 'profile': 'robust', 'eps': 0.0235, 'steps': 150, 'no_id_loss': True}}
cloaked_img, manifest = cloak_image(img, cfg)
cloaked_img.save('{cloaked_path}')
print('Cloaking completed')
                    """
                ]
                run_command(cloak_cmd)
                img_path = cloaked_path

        # Step 2: Generate reference image via Nano-Banana
        ref_path = outdir / "reference.png"
        nb_cmd = [
            "uv", "run", "python", "scripts/nano_banana_smoke.py",
            "--prompt", prompt,
            "--out", str(ref_path)
        ]
        if mock.lower() == "true":
            nb_cmd.append("--mock")
        
        print(f"Running Nano-Banana: {' '.join(nb_cmd)}")
        run_command(nb_cmd)

        # Step 3: Generate 3D world via HunyuanWorld
        world_dir = outdir / "world"
        world_dir.mkdir(exist_ok=True)
        
        hy_cmd = [
            "uv", "run", "python", "adapters/hunyuan_world_runner.py",
            "--out", str(world_dir)
        ]
        
        if img_path and mode == "image":
            hy_cmd.extend(["--image_path", str(img_path)])
        
        if prompt:
            hy_cmd.extend(["--prompt", prompt])
            
        if lite.lower() == "true":
            hy_cmd.append("--lite")
            
        print(f"Running HunyuanWorld: {' '.join(hy_cmd)}")
        run_command(hy_cmd)
        
        # Step 4: Find and link the generated artifact
        try:
            artifact = pick_artifact(world_dir)
            # Create a stable symlink for easy URL access
            stable_name = f"world{artifact.suffix}"
            stable_link = outdir / stable_name
            
            if stable_link.exists():
                stable_link.unlink()
            
            # Copy instead of symlink for better web server compatibility
            shutil.copy2(artifact, stable_link)
            artifact_url = f"/artifacts/{job_id}/{stable_name}"
            
        except FileNotFoundError:
            # Fallback: return the reference image if no 3D artifact found
            artifact_url = f"/artifacts/{job_id}/reference.png"
            print("Warning: No 3D artifact found, using reference image")
        
        return JSONResponse({
            "success": True,
            "job_id": job_id,
            "artifact_url": artifact_url,
            "prompt": prompt,
            "mode": mode,
            "settings": {
                "mock": mock.lower() == "true",
                "lite": lite.lower() == "true", 
                "cloak": cloak.lower() == "true"
            }
        })
        
    except Exception as e:
        print(f"Generation error: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e),
                "job_id": job_id
            }
        )


@app.get("/api/status/{job_id}")
async def get_job_status(job_id: str):
    """Get status of a generation job"""
    job_dir = ART / job_id
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Check what files exist
    files = list(job_dir.iterdir())
    return JSONResponse({
        "job_id": job_id,
        "files": [f.name for f in files],
        "status": "completed" if files else "processing"
    })


@app.get("/")
async def root():
    """Redirect root to the web UI"""
    from fastapi.responses import RedirectResponse
    return RedirectResponse("/index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)