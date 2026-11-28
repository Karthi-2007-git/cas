#!/usr/bin/env python3
"""One-shot pipeline: GPU inference with the trained checkpoints -> tables/figures -> research_outputs/gpu_study.zip

    python3 runme.py              # Linux: uses ./.venv/bin/python, NVIDIA GPU (cuda)
    python3 runme.py --train      # also run the full cross-validated training study first (days)

No training happens unless --train is given. Every step's output is reused if it already exists,
so the script can be rerun after an interruption (--force recomputes everything).
This file uses only the standard library; all real work runs in the project venv:
  Linux   ./.venv/bin/python
  Windows ./.venv-win/Scripts/python.exe   (fallback, for testing)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "research_outputs" / "gpu_study"
LOGS = OUT / "logs"
ZIP = ROOT / "research_outputs" / "gpu_study.zip"
CSV, IMG = "data/cnmc/split.csv", "data/cnmc"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
steps: list[dict] = []


def find_venv_python(override: str | None) -> Path:
    candidates = [Path(override)] if override else [
        ROOT / ".venv" / "bin" / "python",                 # Linux (original environment)
        ROOT / ".venv-win" / "Scripts" / "python.exe",     # Windows
        ROOT / ".venv" / "Scripts" / "python.exe",
    ]
    for c in candidates:
        if c.exists() and (os.name != "nt" or c.suffix == ".exe"):
            return c
    raise SystemExit("No project venv found. Create one first:  python3 -m venv .venv  (see research_outputs/gpu_study/TRAINING.md)")


def run(name: str, args: list[str], py: Path, done: Path | None = None, force: bool = False, required: bool = True) -> bool:
    """Run `python <args>` in the venv, log output, time it, and record it for RESULTS.md.

    A step is skipped on rerun only if it previously exited cleanly (logs/<name>.done) and its
    output `done` still exists; a crashed step leaves no marker and is recomputed.
    """
    cmd_txt = "python " + " ".join(args)
    marker = LOGS / f"{name}.done"
    if done is not None and done.exists() and marker.exists() and not force:
        print(f"[skip] {name}: finished earlier ({done.relative_to(ROOT)})", flush=True)
        steps.append({"name": name, "status": "reused output from an earlier run", "command": cmd_txt,
                      "seconds": json.loads(marker.read_text()).get("seconds", "")})
        return True
    marker.unlink(missing_ok=True)
    print(f"\n=== {name} ===\n>> {cmd_txt}", flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    t0 = time.time()
    with open(LOGS / f"{name}.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen([str(py), *args], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        rc = proc.wait()
    secs = round(time.time() - t0, 1)
    steps.append({"name": name, "status": "ok" if rc == 0 else f"FAILED (exit {rc})", "seconds": secs, "command": cmd_txt})
    print(f"--- {name}: {'ok' if rc == 0 else f'FAILED exit {rc}'} in {secs}s", flush=True)
    if rc == 0:
        marker.write_text(json.dumps({"seconds": secs, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    if rc != 0 and required:
        save_steps()
        raise SystemExit(f"Step '{name}' failed; see {LOGS / (name + '.log')}")
    return rc == 0


def save_steps() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "steps.json").write_text(json.dumps(steps, indent=2))


def ensure_deps(py: Path, skip: bool, requested_device: str) -> None:
    if skip:
        return
    has_torch = subprocess.run([str(py), "-c", "import torch"], capture_output=True).returncode == 0
    if not has_torch and requested_device == "cuda":
        run("install_torch_cuda", ["-m", "pip", "install", "torch", "torchvision", "--index-url", TORCH_INDEX], py)
    elif not has_torch:
        run("install_torch", ["-m", "pip", "install", "torch", "torchvision"], py)
    run("install_requirements", ["-m", "pip", "install", "-r", "requirements.txt"], py)


def check_gpu(py: Path, requested_device: str) -> dict:
    code = ("import json,platform,sys,torch,torchvision\n"
            "ok=torch.cuda.is_available()\n"
            "d={'cuda_available':ok,'torch':torch.__version__,'torchvision':torchvision.__version__,"
            "'cuda_torch':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'python':platform.python_version(),"
            "'platform':platform.platform()}\n"
            "if ok:\n p=torch.cuda.get_device_properties(0); d['gpu']=p.name; d['gpu_memory']=f'{p.total_memory/2**30:.1f} GiB'\n"
            "print(json.dumps(d))")
    res = subprocess.run([str(py), "-c", code], capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"Could not import torch in the venv:\n{res.stderr}")
    info = json.loads(res.stdout.strip().splitlines()[-1])
    if requested_device == "auto" and not info["cuda_available"]:
        info["device"] = "cpu"
        info["venv"] = str(py.relative_to(ROOT)) if py.is_relative_to(ROOT) else str(py)
        print(f"Using CPU: torch {info['torch']} ({info['platform']})", flush=True)
        return info
    if requested_device == "cpu":
        info["device"] = "cpu"
        info["venv"] = str(py.relative_to(ROOT)) if py.is_relative_to(ROOT) else str(py)
        print(f"Using CPU: torch {info['torch']} ({info['platform']})", flush=True)
        return info
    if not info["cuda_available"]:
        raise SystemExit(f"PyTorch in {py} sees no NVIDIA GPU (torch {info['torch']}, CUDA build {info['cuda_torch']}). "
                         f"Use --device cpu or install a CUDA build.")
    if "nvidia" not in info["gpu"].lower():
        raise SystemExit(f"cuda:0 is '{info['gpu']}', not an NVIDIA GPU; refusing to continue.")
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True)
        info["driver"] = smi.stdout.strip().splitlines()[0]
    except (OSError, IndexError):
        pass
    info["venv"] = str(py.relative_to(ROOT)) if py.is_relative_to(ROOT) else str(py)
    info["device"] = requested_device
    print(f"Using GPU: {info['gpu']} ({info['gpu_memory']}), torch {info['torch']} CUDA {info['cuda_torch']}", flush=True)
    return info


def make_zip() -> None:
    """Package research_outputs/gpu_study plus the per-run files the paper needs (no .pt checkpoints)."""
    keep = {"metrics.json", "predictions.csv", "embeddings.npz", "subjects.json", "config.json", "history.json"}
    if ZIP.exists():
        ZIP.unlink()
    n = 0
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, Path("gpu_study") / p.relative_to(OUT)); n += 1
        for sub in ("inference", "gpu"):
            base = ROOT / "runs" / sub
            for p in sorted(base.rglob("*")) if base.exists() else []:
                if p.is_file() and p.name in keep and (p.name == "config.json" or (p.parent / "metrics.json").exists()):
                    zf.write(p, Path("gpu_study") / "runs" / sub / p.relative_to(base)); n += 1
    print(f"\nWrote {ZIP} ({ZIP.stat().st_size / 1e6:.1f} MB, {n} files)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--venv-python", help="path to the venv python (default: ./.venv/bin/python)")
    ap.add_argument("--train", action="store_true", help="run the full CV training study first (compact, resnet, dinov3)")
    ap.add_argument("--skip-install", action="store_true", help="don't pip install requirements")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-pilot", action="store_true", help="skip the feature-level contrastive pilot")
    ap.add_argument("--device", default="auto", help="auto (GPU if available, otherwise CPU) | cuda | cpu")
    ap.add_argument("--pilot-device", default="auto", help="device for the feature pilot (auto | cuda | cpu)")
    ap.add_argument("--workers", type=int, default=2, help="DataLoader workers for inference (0 if workers fail)")
    ap.add_argument("--force", action="store_true", help="recompute steps whose outputs already exist")
    a = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    py = find_venv_python(a.venv_python)
    print(f"Project: {ROOT}\nVenv python: {py}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    ensure_deps(py, a.skip_install, a.device)
    env = check_gpu(py, a.device)
    (LOGS / "env.json").write_text(json.dumps(env, indent=2))

    if not a.skip_tests:
        run("pytest", ["-m", "pytest", "-q"], py, required=False)

    if a.train:
        for stage in ("compact", "resnet", "dinov3"):
            run(f"train_{stage}", ["scripts/run_study.py", "--stage", stage, "--device", a.device], py)
        run("summarize_cv", ["scripts/run_study.py", "--stage", "summarize"], py)

    run("inference", ["scripts/infer_checkpoints.py", "--csv", CSV, "--image-root", IMG, "--output", "runs/inference",
                  "--device", a.device, "--workers", str(a.workers)], py,
        done=ROOT / "runs/inference/dinov2-attention/fold0-seed42/metrics.json", force=a.force)
    run("inference_summary", ["scripts/summarize_cv.py", "--runs", "runs/inference", "--proposed",
                              "dinov3-attention-finetuned", "--output", "research_outputs/gpu_study/inference_summary"], py,
        done=OUT / "inference_summary/paired_tests.md", force=a.force)
    run("morphometry", ["scripts/cell_morphometry.py", "--csv", CSV, "--image-root", IMG, "--max-cells-per-subject", "40",
                        "--output", "research_outputs/gpu_study/morphometry"], py,
        done=OUT / "morphometry/cell_features.csv", force=a.force)
    if not a.skip_pilot:
        run("feature_pilot", ["scripts/feature_contrastive_pilot.py", "--device", a.pilot_device, "--features",
                              "research_outputs/gpu_study/morphometry/cell_features.csv", "--output",
                              "research_outputs/gpu_study/feature_pilot", "--folds", "5", "--repeats", "10"], py,
            done=OUT / "feature_pilot/pilot_tests.json", force=a.force, required=False)
    run("rank_checkpoints", ["scripts/rank_checkpoints.py", "--runs", "runs", "--output",
                             "research_outputs/gpu_study/checkpoints"], py, force=True, required=False)
    steps.append({"name": "total", "status": "ok", "seconds": round(time.time() - t_start, 1), "command": "python3 runme.py"})
    save_steps()
    run("build_results", ["scripts/build_results.py", "--root", ".", "--out", "research_outputs/gpu_study"], py, force=True)
    for doc in ("TRAINING.md",):
        if not (OUT / doc).exists() and (ROOT / doc).exists():
            shutil.copy(ROOT / doc, OUT / doc)
    make_zip()
    print("Done. Results summary: research_outputs/gpu_study/RESULTS.md")


if __name__ == "__main__":
    main()
