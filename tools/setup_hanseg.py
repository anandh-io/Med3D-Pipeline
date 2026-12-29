"""One-time HaN-Seg setup, called from Check deps or standalone Python."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def isolated_env():
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("PYTHON", "NNUNET", "SLICER", "VIRTUAL_ENV", "UV_"))}
    if os.name == "nt":
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep)
                                      if "slicer" not in p.lower())
    env.update(PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1", PIP_PROGRESS_BAR="off")
    return env


def create_runtime(root, from_slicer):
    if not from_slicer:
        import venv
        venv.EnvBuilder(with_pip=True).create(root)
        return
    # PythonSlicer is embedded. Use a disposable bootstrap tool and a private
    # CPython, without installing packages in Slicer or modifying the user's PATH.
    print("Preparing private Python 3.13 for HaN-Seg...", flush=True)
    with tempfile.TemporaryDirectory(prefix="med3d-bootstrap-") as tmp:
        subprocess.run([sys.executable, "-m", "pip", "--isolated", "install", "--no-input",
                        "--disable-pip-version-check", "--no-deps", "--only-binary=:all:",
                        "--target", tmp, "uv==0.9.18"], check=True)
        uv = next(p for p in Path(tmp).rglob("uv.exe" if os.name == "nt" else "uv") if p.is_file())
        env = isolated_env()
        env["UV_PYTHON_INSTALL_DIR"] = str(root.parent / "python")
        subprocess.run([str(uv), "--no-config", "venv", "--managed-python", "--python", "3.13",
                        "--seed", str(root)], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description="Install the non-commercial HaN-Seg CT model locally.")
    parser.add_argument("--cuda", action="store_true", help="Install PyTorch for NVIDIA CUDA 12.8")
    parser.add_argument("--check", action="store_true", help="Verify the existing environment offline")
    parser.add_argument("--slicer", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.slicer and sys.version_info[:2] not in ((3, 12), (3, 13)):
        parser.error("Run this setup with standalone Python 3.12 or 3.13.")
    root = Path.home() / ".med3d" / "hanseg-2.9.2"
    worker = (Path(__file__).with_name("hanseg_worker.py") if args.slicer else
              Path(__file__).resolve().parents[1] / "solidbody_pipeline" / "hanseg_worker.py")
    if not (root / "pyvenv.cfg").is_file():
        if args.check:
            parser.error("HaN-Seg CT is not installed.")
        create_runtime(root, args.slicer)
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = isolated_env()
    def run(*cmd):
        subprocess.run([str(python), "-I", "-u", *cmd], env=env, check=True)

    # Confirm this is our venv before allowing any package changes.
    run("-c", "import sys,pathlib; sys.exit(sys.prefix == sys.base_prefix or "
        "pathlib.Path(sys.prefix).resolve() != pathlib.Path(sys.argv[1]).resolve())", str(root))
    if args.check:
        env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        run(str(worker), "--check")
        return
    index = "cu128" if args.cuda else "cpu"
    pip = ["-m", "pip", "--isolated", "--disable-pip-version-check", "--no-input"]
    run(*pip, "install", "--progress-bar", "off", "--index-url", "https://download.pytorch.org/whl/" + index,
        "torch==2.11.0+" + index, "torchvision==0.26.0+" + index)
    run(*pip, "install", "--progress-bar", "off", "nnunetv2==2.9.2", "torch==2.11.0", "torchvision==0.26.0")
    run(*pip, "check")
    print("Preparing HaN-Seg model weights...", flush=True)
    run(str(worker), "--prepare")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
