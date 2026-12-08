#!/usr/bin/env python3
"""Prepare a dedicated, checksum-pinned REAL Slicer Linux runtime. No remote job.

Default prints the plan. --execute downloads and prepares this LOCAL machine.
It never uploads data, changes a repository, rents compute, or installs a fake
Python package named slicer in place of the real application.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

SLICER_URL = "https://download.slicer.org/bitstream/6911b598ac7b1c95e7934427"
SLICER_SHA512 = "2ea56b6f0c027fa73c832b23c34948e69b1b5124edf337a35f6a062f5cb78e7feb792c11bc02a4986f26e458ddfd954b00255953018bf6cc7d73834aba9f0267"
UPSTREAM_URL = "https://github.com/ciroraggio/SlicerModalityConverter.git"
UPSTREAM_COMMIT = "6dbc764e38ee71756b408cc9257ff6e26bfdc449"
HERE = Path(__file__).resolve().parent


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""): h.update(b)
    return h.hexdigest()


def command(args, log):
    with Path(log).open("a", encoding="utf-8") as f:
        f.write("\nCOMMAND " + json.dumps([str(x) for x in args]) + "\n")
        f.flush()
        subprocess.run([str(x) for x in args], stdout=f, stderr=subprocess.STDOUT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    plan = {"slicer_version": "5.10.0", "revision": "34045", "app_repository_revision": "a2b6d08",
            "slicer_release_commit": "a2b6d082be04274a849884fbb1e85634a9df90fb", "linux_build_date": "2025-11-10",
            "slicer_url": SLICER_URL, "slicer_sha512": SLICER_SHA512,
            "upstream_url": UPSTREAM_URL, "upstream_commit": UPSTREAM_COMMIT,
            "python_expected": "3.12.10", "numpy_preserved": "2.0.2", "torch": "2.5.1+cpu",
            "monai": "1.5.1", "onnxruntime": "1.20.1",
            "status": "PLAN_ONLY_NOT_EXECUTED", "workdir": str(args.workdir.resolve()),
            "system_dependencies": "Ubuntu22.04: libglu1-mesa libpulse-mainloop-glib0 libnss3 libasound2 qt5dxcb-plugin libsm6 xvfb xauth git ca-certificates"}
    print(json.dumps(plan, indent=2))
    if not args.execute: return
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        raise SystemExit("This pinned binary is Linux x86_64 only")
    root = args.workdir.resolve()
    if root.exists() and any(root.iterdir()):
        raise SystemExit("Choose a NEW runtime workdir; do not overwrite an existing installation")
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 12*1024**3:
        raise SystemExit("Less than 12GiB free for runtime plus a one-case trace budget")
    if not shutil.which("git") or not shutil.which("xvfb-run"):
        raise SystemExit("Install documented system dependencies first; no automatic sudo is performed")
    log = root/"bootstrap.log"
    archive = root/"Slicer-5.10.0-linux-amd64.tar.gz"
    with urllib.request.urlopen(SLICER_URL, timeout=120) as src, archive.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024*1024)
    actual = digest(archive, "sha512")
    if actual != SLICER_SHA512:
        raise SystemExit(f"OFFICIAL ARCHIVE CHECKSUM MISMATCH: {actual}; archive was NOT executed")
    extract = root/"slicer_binary"
    extract.mkdir()
    with tarfile.open(archive, "r:gz") as tf:
        # Official archive already authenticated by SHA512; still reject unsafe paths.
        for member in tf.getmembers():
            target = (extract/member.name).resolve()
            if not target.is_relative_to(extract): raise ValueError("Unsafe archive path")
            if member.issym() or member.islnk():
                link = (target.parent/member.linkname).resolve() if member.issym() else (extract/member.linkname).resolve()
                if not link.is_relative_to(extract): raise ValueError("Unsafe archive link")
            if member.isdev() or member.isfifo(): raise ValueError("Unexpected archive special file")
        tf.extractall(extract)
    matches = list(extract.glob("*/Slicer"))
    if len(matches) != 1: raise RuntimeError(f"Expected one real Slicer launcher, found {matches}")
    slicer_executable = matches[0]
    python_slicer = slicer_executable.parent/"bin/PythonSlicer"
    if not python_slicer.is_file(): raise RuntimeError("Official PythonSlicer launcher not found")
    repo = root/"SlicerModalityConverter"
    command(["git", "init", str(repo)], log)
    command(["git", "-C", repo, "remote", "add", "origin", UPSTREAM_URL], log)
    command(["git", "-C", repo, "fetch", "--depth", "1", "origin", UPSTREAM_COMMIT], log)
    command(["git", "-C", repo, "checkout", "--detach", UPSTREAM_COMMIT], log)
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if head != UPSTREAM_COMMIT: raise RuntimeError("Extension commit mismatch")
    expected = json.loads((HERE.parent/"vendor/upstream_manifest.json").read_text())["files_sha256"]
    paths = {"ModelBase.py": "ModelBase.py", "FedSynthBrainBaseModel.py": "ModelsImpl/FedSynthBrainBaseModel.py",
             "FedSynthBrainLiModel.py": "ModelsImpl/FedSynthBrainLiModel.py", "customTransformsUtils.py": "Utils/customTransformsUtils.py"}
    for name, relative in paths.items():
        if digest(repo/"ModalityConverter/ModalityConverterLib"/relative) != expected[name]:
            raise RuntimeError(f"Extension source hash mismatch: {name}")
    # Keep stock Slicer NumPy/ITK/SimpleITK; do not replace its compiled core.
    constraints = root/"slicer_constraints.txt"
    constraints.write_text("numpy==2.0.2\ntorch==2.5.1+cpu\nsympy==1.13.1\n", encoding="utf-8")
    command([python_slicer, "-c", "import sys,numpy; assert sys.version_info[:3]==(3,12,10),sys.version; assert numpy.__version__=='2.0.2',numpy.__version__"], log)
    command([python_slicer, "-m", "pip", "install", "--only-binary=:all:", "--no-cache-dir", "--constraint", constraints,
             "--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.5.1+cpu"], log)
    command([python_slicer, "-m", "pip", "install", "--only-binary=:all:", "--no-cache-dir", "--constraint", constraints,
             "monai==1.5.1", "onnxruntime==1.20.1"], log)
    command([python_slicer, "-m", "pip", "check"], log)
    freeze = subprocess.check_output([str(python_slicer), "-m", "pip", "freeze", "--all"], text=True)
    (root/"slicer_pip_freeze.txt").write_text(freeze, encoding="utf-8")
    result = {**plan, "status": "BOOTSTRAPPED_PENDING_REAL_APP_PREFLIGHT",
              "slicer_executable": str(slicer_executable), "python_slicer": str(python_slicer),
              "extension_root": str(repo), "actual_archive_sha512": actual,
              "archive_bytes": archive.stat().st_size, "extension_head": head}
    (root/"runtime.json").write_text(json.dumps(result, indent=2)+"\n")
    print("Prepared real runtime; run launch_slicer.py --preflight. No research case has run.")


if __name__ == "__main__": main()
