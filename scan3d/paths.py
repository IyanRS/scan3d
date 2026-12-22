"""Project-wide paths and model file locations."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
SUBJECTS = Path(os.environ.get("SCAN3D_SUBJECTS", ROOT / "subjects"))

# Weights fetched by `python -m scan3d setup` (URL, expected minimum size in bytes).
DOWNLOADS = {
    "pose_landmarker_heavy.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
        10_000_000,
    ),
    "selfie_multiclass_256x256.tflite": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
        5_000_000,
    ),
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx",
        100_000,
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
        "face_recognition_sface_2021dec.onnx",
        10_000_000,
    ),
}

# Ultralytics downloads this itself on first use (from its own GitHub releases).
YOLO_WEIGHTS = "yolo11s-seg.pt"

# SMPL-X cannot be downloaded automatically: it needs a free registration at
# https://smpl-x.is.tue.mpg.de . Put SMPLX_NEUTRAL.npz (and optionally
# SMPLX_MALE.npz / SMPLX_FEMALE.npz) in models/smplx/.
SMPLX_DIR = Path(os.environ.get("SCAN3D_SMPLX_DIR", MODELS / "smplx"))  # override for tests


def model_path(name: str) -> Path:
    p = MODELS / name
    if not p.exists():
        raise FileNotFoundError(
            f"Missing model file {p}. Run `python -m scan3d setup` first."
        )
    return p


def smplx_path(gender: str = "neutral") -> Path:
    p = SMPLX_DIR / f"SMPLX_{gender.upper()}.npz"
    if not p.exists():
        raise FileNotFoundError(
            f"Missing {p}.\nRegister at https://smpl-x.is.tue.mpg.de, download the "
            "SMPL-X model (npz version) and copy SMPLX_{NEUTRAL,MALE,FEMALE}.npz "
            f"into {SMPLX_DIR}."
        )
    return p


def find_blender() -> str:
    """SCAN3D_BLENDER if set, else blender on the PATH, else the usual install folders (own installer, Steam)."""
    found = os.environ.get("SCAN3D_BLENDER") or shutil.which("blender")
    if found:
        return found
    if os.name == "nt":
        roots = [Path(f"{c}:/") for c in "CDEFGH" if Path(f"{c}:/").exists()]
        spots = [p for r in roots for pat in ("Program Files/Blender Foundation/Blender*/blender.exe",
                 "SteamLibrary/steamapps/common/Blender/blender.exe",
                 "Program Files (x86)/Steam/steamapps/common/Blender/blender.exe") for p in sorted(r.glob(pat))]
        if spots:
            return str(spots[-1])
    return "blender"


def subject_dir(name: str) -> Path:
    d = SUBJECTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d
