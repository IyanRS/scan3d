"""Per-frame focal length (zoom) from the Sapiens 2 pointmap.

The pointmap gives a 3-D point per pixel of the person crop. X/Z and Y/Z do not
depend on the predicted depth scale, so regressing pixel position on them gives
the focal length the network sees in the crop: u = f * X/Z + cx. The crop is a
scaled copy of the frame, so dividing by that scale gives the focal length in
frame pixels. Frames where the regression fits badly (blends, occlusions, wrong
person) get the median of the good ones.

Saves subjects/<name>/camera.npz: keys, focal_px, estimate_px, rms, ok.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .sapiens import H, W, STORE, HAIR_IDS, crop_affine, load_sapiens
from .texture import read_frames
from .paths import MODELS

MAX_RMS = 12.0             # crop px; good frames fit to 2-8 px
F_RANGE = (0.3, 8.0)       # focal / longest side, plausible range


def _pointmap_model(dev):
    import transformers as T
    d = MODELS / "sapiens2" / "pointmap"
    if not (d / "model.safetensors").exists():
        src = next(d.glob("sapiens2_*.safetensors"))
        try:
            (d / "model.safetensors").hardlink_to(src)
        except OSError:
            import shutil
            shutil.copyfile(src, d / "model.safetensors")
    return T.Sapiens2ForPointmapEstimation.from_pretrained(str(d)).to(dev).eval()


def implied_focal(P, seg):
    """(focal in crop px, rms px) from a pointmap (h,w,3) at stored-map resolution."""
    m = (seg > 0) & ~np.isin(seg, HAIR_IDS)
    m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    v, u = np.nonzero(m)
    if len(u) < 500:
        return None, np.inf
    X, Y, Z = P[v, u, 0], P[v, u, 1], P[v, u, 2]
    ok = Z > 1e-3
    a, b = X[ok] / Z[ok], Y[ok] / Z[ok]
    uu, vv = (u[ok] + 0.5) * STORE - 0.5, (v[ok] + 0.5) * STORE - 0.5
    A = np.stack([np.concatenate([a, b]), np.concatenate([np.ones_like(a), np.zeros_like(b)]),
                  np.concatenate([np.zeros_like(a), np.ones_like(b)])], 1)
    y = np.concatenate([uu, vv])
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(sol[0]), float(np.sqrt(np.mean((A @ sol - y) ** 2)))


@torch.no_grad()
def run_camera(subject: Path, log=print):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sap = load_sapiens(subject)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    model = None
    keys, est, rms, longside = [], [], [], []
    t0 = time.time()
    for f in sorted((subject / "obs").glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        video = json.loads(f.with_suffix(".json").read_text())["video"]
        frames = [int(x) for x in d["frame"]]
        sq = {fr: d["sq"][j] for j, fr in enumerate(frames)}
        ls = float(max(d["size"]))
        for fr, bgr in read_frames(video, frames):
            key = f"{f.stem}:{fr}"
            if key not in sap:
                continue
            model = model or _pointmap_model(dev)
            M = crop_affine(sq[fr])
            crop = cv2.warpAffine(bgr, M, (W, H), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_CUBIC)
            x = torch.as_tensor(crop[..., ::-1].copy(), device=dev).permute(2, 0, 1)[None].float() / 255
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                o = model(pixel_values=(x - mean) / std)
            P = F.interpolate(o.pointmaps.float(), (H // STORE, W // STORE), mode="bilinear",
                              align_corners=False)[0].permute(1, 2, 0).cpu().numpy()
            fc, r = implied_focal(P, sap[key][2])
            keys.append(key); rms.append(r); longside.append(ls)
            est.append(np.nan if fc is None else fc / M[0, 0])
    est, rms, longside = np.array(est), np.array(rms), np.array(longside)
    mult = est / longside
    ok = (rms < MAX_RMS) & (mult > F_RANGE[0]) & (mult < F_RANGE[1])
    fallback = float(np.median(mult[ok])) if ok.any() else 0.9
    focal = np.where(ok, est, fallback * longside)
    np.savez(subject / "camera.npz", keys=np.array(keys), focal_px=focal, estimate_px=est, rms=rms, ok=ok)
    q = np.percentile(mult[ok], [10, 50, 90]) if ok.any() else [np.nan] * 3
    log(f"camera: zoom estimated for {ok.sum()} of {len(keys)} frames in {time.time() - t0:.0f}s; "
        f"focal/longest side p10 {q[0]:.2f}, median {q[1]:.2f}, p90 {q[2]:.2f}; others get {fallback:.2f}")


def load_camera(subject: Path):
    """{key: focal in frame px} or {} when `camera` has not run."""
    f = subject / "camera.npz"
    if not f.exists():
        return {}
    d = np.load(f)
    return {str(k): float(v) for k, v in zip(d["keys"], d["focal_px"])}
