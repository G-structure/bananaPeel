import os
import shutil
import subprocess
import trimesh


def _which(name: str) -> str | None:
    path = shutil.which(name)
    return path


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stdout)


def process_file(input_path, output_path):
    r"""Convert a PLY file to Draco format.
    Args:
        input_path (str): Path to the input PLY file.
        output_path (str): Path to save the output Draco file.
    """
    # First try trimesh's Draco export path
    try:
        mesh = trimesh.load(input_path)
        export_data = trimesh.exchange.ply.export_draco(mesh)
        with open(output_path, 'wb') as f:
            f.write(export_data)
        return
    except Exception as e:
        print(f"Trimesh Draco export failed: {e}. Trying draco_encoder CLI...")

    # Fallback to draco_encoder CLI if available
    draco = os.environ.get("DRACO_ENCODER") or _which("draco_encoder")
    if draco:
        try:
            _run([draco, "-i", str(input_path), "-o", str(output_path)])
            return
        except Exception as e:
            print(f"draco_encoder CLI failed: {e}")

    # As a last resort, write the input file path to indicate failure location
    raise RuntimeError(
        "Draco export failed: neither trimesh nor draco_encoder produced output. "
        "Ensure Draco is built and on PATH, or set DRACO_ENCODER env to the encoder binary."
    )
