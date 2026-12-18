"""Make gsplat's CUDA kernels compile on Windows.

gsplat (Apache-2.0) compiles its CUDA code the first time it is imported. On
Windows that needs the MSVC compiler environment, a CUDA toolkit whose nvcc
supports that MSVC, ninja, and the standard-conforming preprocessor. Call
`prepare()` before importing gsplat; it sets all of this up for the current
process only and never changes system settings.

`patch()` fixes three small Windows-only problems in gsplat 1.5.3's sources
(a GCC-only flag, and two template signatures where MSVC treats a top-level
`const` as part of the name, so the linker can't find them). It edits the
installed package and is safe to run again.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

VSWHERE = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
    "Microsoft Visual Studio/Installer/vswhere.exe"


def _machine_env() -> dict[str, str]:
    """System variables as stored now: a shell opened before a CUDA install won't have them."""
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")
        out, i = {}, 0
        while True:
            try:
                k, v, _ = winreg.EnumValue(key, i)
            except OSError:
                return out
            out[k], i = str(v), i + 1
    except OSError:
        return {}


def _cuda_home() -> str | None:
    import torch
    want = (torch.version.cuda or "").split(".")[0]         # toolkit major must match torch's
    if os.environ.get("CUDA_HOME") and Path(os.environ["CUDA_HOME"], "bin/nvcc.exe").exists():
        return os.environ["CUDA_HOME"]
    found = []
    for k, v in {**_machine_env(), **os.environ}.items():    # CUDA_PATH_V13_5 = ...
        if k.upper().startswith("CUDA_PATH_V") and Path(v, "bin/nvcc.exe").exists():
            major, minor = k.upper()[11:].split("_")[:2]
            if major == want:
                found.append((int(minor), v))
    if found:
        return max(found)[1]
    v = os.environ.get("CUDA_PATH")
    return v if v and Path(v, "bin/nvcc.exe").exists() else None


def _msvc_env() -> dict[str, str] | None:
    if not VSWHERE.exists():
        return None
    root = subprocess.run([str(VSWHERE), "-latest", "-products", "*", "-property", "installationPath"],
                          capture_output=True, text=True).stdout.strip()
    bat = Path(root, "VC/Auxiliary/Build/vcvars64.bat")
    if not bat.exists():
        return None
    out = subprocess.run(f'"{bat}" >nul && set', shell=True, capture_output=True, text=True).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def prepare():
    if os.name != "nt" or os.environ.get("SCAN3D_GSPLAT_READY"):
        return
    env = _msvc_env()
    if env is None:
        raise RuntimeError("gsplat needs Visual Studio's C++ build tools (Desktop development with C++).")
    cuda = _cuda_home()
    if cuda is None:
        raise RuntimeError("gsplat needs a CUDA toolkit matching PyTorch's CUDA version "
                           "(and new enough for your Visual Studio); none was found.")
    for k in ("PATH", "INCLUDE", "LIB", "LIBPATH"):
        if k in env:
            os.environ[k] = env[k]
    os.environ["PATH"] = os.pathsep.join([str(Path(cuda, "bin")), str(Path(sys.executable).parent),
                                          os.environ["PATH"]])           # nvcc, ninja
    os.environ["CUDA_HOME"] = os.environ["CUDA_PATH"] = cuda
    os.environ["DISTUTILS_USE_SDK"] = "1"
    os.environ.setdefault("NVCC_APPEND_FLAGS", "-Xcompiler /Zc:preprocessor")  # CCCL needs it
    os.environ.setdefault("CL", "/Zc:preprocessor")
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        import torch
        if torch.cuda.is_available():
            os.environ["TORCH_CUDA_ARCH_LIST"] = "%d.%d" % torch.cuda.get_device_capability()
    os.environ["SCAN3D_GSPLAT_READY"] = "1"


# (file, text to find, replacement); each applies only if the text is still there
_FIXES = [
    ("cuda/_backend.py",
     'extra_cflags = [opt_level, "-Wno-attributes"]',
     'extra_cflags = [opt_level] if os.name == "nt" else [opt_level, "-Wno-attributes"]'),
]
_CONST_FIXES = {                                             # drop top-level const in __INS__
    "cuda/csrc/RasterizeToPixels2DGSBwd.cu": ["v_means2d", "v_ray_transforms", "v_colors",
                                              "v_opacities", "v_normals", "v_densify"],
    "cuda/csrc/RasterizeToPixelsFromWorld3DGSFwd.cu": ["rs_type", "renders", "alphas", "last_ids"],
}


def patch(root: Path | None = None) -> list[str]:
    import re
    import gsplat
    root = root or Path(gsplat.__file__).parent
    changed = []
    for rel, old, new in _FIXES:
        f = root / rel
        s = f.read_text(encoding="utf-8")
        if old in s and new not in s:
            f.write_text(s.replace(old, new), encoding="utf-8")
            changed.append(rel)
    for rel, names in _CONST_FIXES.items():
        f = root / rel
        s = f.read_text(encoding="utf-8")
        start = s.find("#define __INS__")
        if start < 0:
            continue
        end = s.find("\n\n", start)
        block = s[start:end]
        fixed = block
        for n in names:
            fixed = re.sub(r"(,[\s\\]*|\([\s\\]*)const\s+([^,()]*?\b%s\b)" % n, r"\1\2", fixed)
        if fixed != block:
            f.write_text(s[:start] + fixed + s[end:], encoding="utf-8")
            changed.append(rel)
    return changed
