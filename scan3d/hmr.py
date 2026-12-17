"""Learned SMPL-X estimates per frame with Multi-HMR (NAVER, non-commercial licence).

Multi-HMR regresses SMPL-X shape, pose and camera translation for every person
in an image. Here it runs on a square crop around the tracked subject, taken
from the full-resolution video frame, and the detection closest to the crop
centre is kept. Its per-frame shape estimates are pooled into one body shape
that the optimisation-based fit then starts from.

Code: third_party/multi-hmr   Weights: models/multihmr/multiHMR_896_L.pt
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

from .paths import MODELS, ROOT

REPO = ROOT / "third_party" / "multi-hmr"
CKPT = MODELS / "multihmr" / "multiHMR_896_L.pt"
FOV_DEG = 60.0


def _import_repo():
    """Import Multi-HMR's model without its rendering/demo dependencies."""
    if "pyrender" not in sys.modules:              # only used by its visualisation code
        sys.modules["pyrender"] = types.ModuleType("pyrender")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import utils.constants as C                    # repo-relative paths -> ours
    # expects <dir>/smplx/SMPLX_NEUTRAL.npz (official 10,475-vertex SMPL-X v1.1)
    C.SMPLX_DIR = str(MODELS)
    C.MEAN_PARAMS = str(MODELS / "multihmr" / "smpl_mean_params.npz")
    import utils
    utils.SMPLX_DIR, utils.MEAN_PARAMS = C.SMPLX_DIR, C.MEAN_PARAMS
    import blocks.smpl_layer as sl
    sl.SMPLX_DIR = C.SMPLX_DIR
    # build the DINOv2 backbone from the local copy of Meta's code (no torch.hub fetch)
    dino = ROOT / "third_party" / "dinov2"
    import blocks.dinov2 as bd
    _hub_load = torch.hub.load
    def _local(repo, name, *a, **k):
        if repo == "facebookresearch/dinov2":
            return _hub_load(str(dino), name, *a, source="local", **k)
        return _hub_load(repo, name, *a, **k)
    bd.torch.hub.load = _local
    import model as M
    M.MEAN_PARAMS = C.MEAN_PARAMS
    return M


class HMR:
    def __init__(self, device="cuda"):
        M = _import_repo()
        ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
        kw = dict(vars(ckpt["args"]))
        kw["type"] = ckpt["args"].train_return_type
        kw["img_size"] = ckpt["args"].img_size[0]
        self.size = kw["img_size"]
        self.model = M.Model(**kw).to(device).eval()
        self.model.load_state_dict(ckpt["model_state_dict"], strict=False)
        self.device = device
        f = self.size / (2 * np.tan(np.radians(FOV_DEG) / 2))
        K = torch.eye(3)
        K[0, 0] = K[1, 1] = f
        K[0, 2] = K[1, 2] = self.size / 2
        self.K = K[None].to(device)

    @torch.no_grad()
    def __call__(self, rgb_square: np.ndarray, target_kp: np.ndarray | None = None):
        """rgb_square: HxWx3 uint8 RGB, square. Returns the tracked person or None.

        target_kp: (n,3) MediaPipe keypoints of the tracked person in this crop's pixels
        (x, y, visibility); the detection whose joints land nearest them is kept.
        Without it, the most central detection is used."""
        import cv2
        img = cv2.resize(rgb_square, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = (img.astype(np.float32) / 255 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        x = torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(self.device)
        with torch.autocast("cuda", enabled=self.device == "cuda"):
            humans = self.model(x, is_training=False, nms_kernel_size=3, det_thresh=0.3, K=self.K)
        if not humans:
            return None
        c = self.size / 2
        def dist(h):
            if target_kp is None:
                return float(((h["loc"].float() - c) ** 2).sum())
            j = h["j2d"].float().cpu().numpy()
            # SMPL-X joints vs MediaPipe: nose, shoulders, elbows, wrists, hips, knees, ankles
            pairs = [(55, 0), (16, 11), (17, 12), (18, 13), (19, 14), (20, 15), (21, 16),
                     (1, 23), (2, 24), (4, 25), (5, 26), (7, 27), (8, 28)]
            e = [np.linalg.norm(j[a] - target_kp[b, :2]) for a, b in pairs if target_kp[b, 2] > 0.5]
            return float(np.median(e)) if e else 1e9
        h = min(humans, key=dist)
        return {
            "betas": h["shape"].float().cpu().numpy().reshape(-1),
            "expression": h["expression"].float().cpu().numpy().reshape(-1),
            "rotvec": h["rotvec"].float().cpu().numpy().reshape(-1, 3),   # 53: global + body + hands + jaw...
            "transl": h["transl_pelvis"].float().cpu().numpy().reshape(-1),
            "j2d": h["j2d"].float().cpu().numpy(),
            "v3d": h["v3d"].float().cpu().numpy(),
            "score": float(h["scores"]),
            "n_people": len(humans),
        }


def run_hmr(subject: Path, log=print) -> Path:
    """Multi-HMR on every observation frame (full-resolution crops) -> subject/hmr.npz."""
    import json
    import cv2
    from .observe import crop_square
    from .texture import read_frames
    hmr = HMR()
    keys, rec = [], {k: [] for k in ("betas", "rotvec", "transl", "score", "j2d", "sq")}
    for npz in sorted((subject / "obs").glob("*.npz")):
        d = np.load(npz, allow_pickle=True)
        meta = json.loads(npz.with_suffix(".json").read_text())
        sq_of = {int(f): sq for f, sq in zip(d["frame"], d["sq"])}
        for fr, bgr in read_frames(meta["video"], list(sq_of)):
            crop = crop_square(bgr, sq_of[fr], hmr.size)[..., ::-1].copy()
            j = list(sq_of).index(fr)
            kp = d["kp"][j].copy()                           # frame pixels -> crop pixels
            sc = hmr.size / (sq_of[fr][2] - sq_of[fr][0])
            kp[:, :2] = (kp[:, :2] - sq_of[fr][:2]) * sc
            r = hmr(crop, kp)
            if r is None:
                continue
            keys.append(f"{npz.stem}:{fr}")
            for k in ("betas", "rotvec", "transl", "score", "j2d"):
                rec[k].append(r[k])
            rec["sq"].append(sq_of[fr])
        log(f"  {npz.stem}: {sum(k.startswith(npz.stem) for k in keys)} frames")
    out = subject / "hmr.npz"
    np.savez(out, keys=np.array(keys), size=hmr.size, focal=float(hmr.K[0, 0, 0]),
             **{k: np.stack(v) for k, v in rec.items()})
    log(f"Multi-HMR: {len(keys)} frames -> {out}")
    return out
