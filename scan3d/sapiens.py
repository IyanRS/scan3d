"""Per-frame dense measurements from Meta's Sapiens 2 (local, models/sapiens2/).

For every observed frame of the tracked person: a 1024x768 crop around them, then
body-part segmentation (29 classes) and per-pixel surface normals. Stored at half
resolution in subjects/<name>/sapiens/<video id>.npz:

  frame (N,)          video frame index
  A     (N,2,3)       affine: full-frame pixel -> stored-map pixel
  normal (N,512,384,3) int8, unit normal * 127, camera frame as the model gives it
  seg   (N,512,384)   uint8 class id (CLASSES)
  kp    (N,308,3)     keypoints in stored-map pixels + confidence (KP_NAMES order)

Sapiens 2 weights are under Meta's Sapiens license (see models/sapiens2/*/README.md).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .paths import MODELS
from .texture import read_frames

H, W = 1024, 768          # model input (rows, cols)
STORE = 2                 # stored maps are downsampled by this
CLASSES = ["Background", "Apparel", "Eyeglass", "Face_Neck", "Hair", "Left_Foot", "Left_Hand",
           "Left_Lower_Arm", "Left_Lower_Leg", "Left_Shoe", "Left_Sock", "Left_Upper_Arm",
           "Left_Upper_Leg", "Lower_Clothing", "Right_Foot", "Right_Hand", "Right_Lower_Arm",
           "Right_Lower_Leg", "Right_Shoe", "Right_Sock", "Right_Upper_Arm", "Right_Upper_Leg",
           "Torso", "Upper_Clothing", "Lower_Lip", "Upper_Lip", "Lower_Teeth", "Upper_Teeth", "Tongue"]
CLOTH_IDS = [CLASSES.index(c) for c in ("Apparel", "Lower_Clothing", "Upper_Clothing", "Left_Shoe",
                                         "Right_Shoe", "Left_Sock", "Right_Sock", "Eyeglass")]
HAIR_IDS = [CLASSES.index("Hair")]
NON_BODY_IDS = [CLASSES.index(c) for c in ("Lower_Teeth", "Upper_Teeth", "Tongue")]
# the 308 keypoints we use by name (index in the model's output, Sapiens2 keypoints308 order)
KP = {"nose": 0, "left_eye": 1, "right_eye": 2, "left_ear": 3, "right_ear": 4, "left_shoulder": 5,
      "right_shoulder": 6, "left_elbow": 7, "right_elbow": 8, "left_hip": 9, "right_hip": 10,
      "left_knee": 11, "right_knee": 12, "left_ankle": 13, "right_ankle": 14, "left_big_toe": 15,
      "left_heel": 17, "right_big_toe": 18, "right_heel": 20, "right_wrist": 41, "left_wrist": 62,
      "neck": 69, "tip_of_chin": 77, "l_inner_eye": 96, "l_outer_eye": 97, "r_inner_eye": 120,
      "r_outer_eye": 121, "tip_of_nose": 178, "center_of_upper_inner_lip": 206, "center_of_lower_inner_lip": 207}


def crop_affine(sq, margin=1.1):
    """2x3 affine from frame pixels to the 1024x768 model crop, centred on the
    person's square box, scaled so the box height (x margin) fills the crop."""
    x0, y0, x1, y1 = (float(v) for v in sq)
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * margin
    k = H / s
    return np.float32([[k, 0, W / 2 - k * cx], [0, k, H / 2 - k * cy]])


def _model(task, dev):
    import transformers as T
    cls = {"seg": T.Sapiens2ForSemanticSegmentation, "normal": T.Sapiens2ForNormalEstimation,
           "pose": T.Sapiens2ForPoseEstimation}[task]
    d = MODELS / "sapiens2" / task
    if not (d / "model.safetensors").exists():      # weights as downloaded keep their own name
        src = next(d.glob("sapiens2_*.safetensors"))
        try:
            (d / "model.safetensors").hardlink_to(src)
        except OSError:
            import shutil
            shutil.copyfile(src, d / "model.safetensors")
    return cls.from_pretrained(str(d)).to(dev).eval()


@torch.no_grad()
def run_sapiens(subject: Path, log=print):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = subject / "sapiens"
    out_dir.mkdir(exist_ok=True)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    for f in sorted((subject / "obs").glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        video = json.loads(f.with_suffix(".json").read_text())["video"]
        frames = [int(x) for x in d["frame"]]
        sq_of = {fr: d["sq"][j] for j, fr in enumerate(frames)}
        crops, A = {}, {}
        for fr, bgr in read_frames(video, frames):
            M = crop_affine(sq_of[fr])
            crops[fr] = cv2.warpAffine(bgr, M, (W, H), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_CUBIC)
            A[fr] = M / STORE
        frames = [fr for fr in frames if fr in crops]
        n = len(frames)
        normal = np.zeros((n, H // STORE, W // STORE, 3), np.int8)
        seg = np.zeros((n, H // STORE, W // STORE), np.uint8)
        kp = np.zeros((n, 308, 3), np.float32)
        todo = ["seg", "normal", "pose"]
        old = out_dir / f"{f.stem}.npz"
        if old.exists():                                   # keep what is already computed
            o = np.load(old)
            if list(o["frame"]) == frames:
                for task, key, arr in (("seg", "seg", seg), ("normal", "normal", normal), ("pose", "kp", kp)):
                    if key in o.files:
                        arr[:] = o[key]; todo.remove(task)
        for task in todo:
            m = _model(task, dev)
            t0 = time.time()
            for i, fr in enumerate(frames):
                x = torch.as_tensor(crops[fr][..., ::-1].copy(), device=dev).permute(2, 0, 1)[None].float() / 255
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                    o = m(pixel_values=(x - mean) / std)
                if task == "pose":
                    hm = o.heatmaps.float()[0]                       # (308,h,w)
                    K_, hh, ww = hm.shape
                    sc, idx = hm.view(K_, -1).max(1)
                    ys, xs = (idx // ww).float(), (idx % ww).float()
                    # sub-pixel: quarter step toward the larger neighbour
                    xi, yi = xs.long(), ys.long()
                    gx = hm[torch.arange(K_), yi, (xi + 1).clamp(max=ww - 1)] - hm[torch.arange(K_), yi, (xi - 1).clamp(min=0)]
                    gy = hm[torch.arange(K_), (yi + 1).clamp(max=hh - 1), xi] - hm[torch.arange(K_), (yi - 1).clamp(min=0), xi]
                    xs, ys = xs + 0.25 * gx.sign(), ys + 0.25 * gy.sign()
                    sx, sy = (W / STORE) / ww, (H / STORE) / hh
                    kp[i] = torch.stack([(xs + 0.5) * sx - 0.5, (ys + 0.5) * sy - 0.5, sc], -1).cpu().numpy()
                elif task == "seg":
                    lg = F.interpolate(o.logits.float(), (H, W), mode="bilinear", align_corners=False)
                    seg[i] = lg.argmax(1)[0, ::STORE, ::STORE].byte().cpu().numpy()
                else:
                    nm = F.interpolate(o.normals.float(), (H // STORE, W // STORE), mode="bilinear",
                                       align_corners=False)
                    nm = F.normalize(nm, dim=1)[0].permute(1, 2, 0)
                    normal[i] = (nm * 127).round().clamp(-127, 127).to(torch.int8).cpu().numpy()
            log(f"sapiens {task}: {n} frames of {f.stem} in {time.time() - t0:.0f}s")
            del m
            if dev == "cuda":
                torch.cuda.empty_cache()
        np.savez(out_dir / f"{f.stem}.npz", frame=np.array(frames), A=np.stack([A[fr] for fr in frames]),
                 normal=normal, seg=seg, kp=kp)
        log(f"sapiens: saved {out_dir / (f.stem + '.npz')}")


def load_sapiens(subject: Path):
    """{ 'video:frame': (A 2x3, normal (h,w,3) float32 unit, seg (h,w) uint8, kp (308,3) or None) }"""
    res = {}
    for f in sorted((subject / "sapiens").glob("*.npz")):
        d = np.load(f)
        # read each array once: indexing the npz itself re-reads the whole array every time
        A, normal, seg = d["A"], d["normal"], d["seg"]
        kp = d["kp"] if "kp" in d.files else None
        for j, fr in enumerate(d["frame"]):
            res[f"{f.stem}:{int(fr)}"] = (A[j], normal[j].astype(np.float32) / 127, seg[j],
                                          None if kp is None else kp[j])
    return res
