"""Gaussian avatar of the person as filmed (clothes and hair included).

The person is a cloud of 2D Gaussians (small flat discs, "surfels") in a rest
pose. For every frame the fitted body carries each disc into that frame: a disc
moves with the body vertices nearest to it (their skinning transforms, plus the
expression and pose correctives those vertices get). Every shot is therefore
just another view of the same rest-pose person, whatever the zoom or angle.

The discs are trained against each frame's crop:
* colour, through a per-frame colour correction (3x3 + offset) so the stage
  lighting of one shot isn't baked into the person's colours
* outline: the discs must cover the person (clothes and hair included) and
  nothing else; held objects and parts of the crop outside the video are unknown
* Sapiens normals: the discs' orientation must match the measured surface
* Sapiens depth (pointmap), scaled per frame to the fitted body
The discs start from a point cloud: every training frame's Sapiens depth,
back-projected, carried into the rest pose and merged. gsplat (Apache-2.0)
renders the discs and grows / prunes them where the images ask for it.
Late in training each frame's pose is refined against the images as well.

One frame in HOLDOUT is held out and only used to judge the result; which ones is decided by
the frame's name, so the same frames stay held out when frames are added or dropped.
Writes subjects/<name>/avatar/: data.pt (prepared frames), avatar.pt, renders.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import zlib
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import gsplat_env
from .body_model import J, SMPLXLite
from .outline import SKIN_IDS, frame_focal, in_frame, target_person
from .paths import smplx_path
from .light import (SH_C, TONE_IDS, channel_weight, log_chroma, overall_tint, sh_basis, sh_neutral,
                    shading, tint_gains, to_linear, to_srgb)
from .sapiens import CLASSES, CLOTH_IDS, H, HAIR_IDS, STORE, W, crop_affine, load_sapiens

HOLDOUT = 5            # one usable frame in 5 is kept out of training
KNN = 4                # body vertices that carry each disc
VOXEL = 0.008          # m, point cloud merge grid
MAX_BODY_DIST = 0.25   # m, depth points further than this from the body are dropped
MAX_DEPTH_STEP = 0.03  # m between neighbouring pixels: steeper is a depth edge ("flying pixels")
AGREE_CELL, AGREE_MIN = 0.02, 3   # keep rest-pose points that this many frames put in the same 2 cm cell
PTS_PER_FRAME = 40000
DEPTH_SPREAD_MAX = 0.025   # m, frames whose depth doesn't agree with the body this well aren't used for depth
STEPS = 15000
POSE_FROM = 0.05       # fraction of training after which poses are refined too
POSE_DEPTH_FALLOFF = 0.3   # joints further down the body's joint tree get a looser pose prior
W_PART = 0.1           # rendered body-part labels must agree with Sapiens' part labels
GRID = (8, 16, 16)     # per-frame colour grid: brightness bins, rows, columns
W_GRID_TV, GRID_LR = 10.0, 2e-3
W_LPIPS, LPIPS_FROM, LPIPS_PATCH = 0.1, 0.3, 256   # perceptual loss: weight, start, patch side (px)
# full-resolution close-ups of the face and hands, cut from the video where the training map shrinks them
PATCH, PATCH_MIN = 160, 64   # close-up side in px: at most, and at least
PATCH_GAIN = 1.5             # cut one only where it holds at least this much more detail than the map
PATCH_FROM, W_PATCH = 0.1, 1.0
W_SSIM, W_MASK, W_NORMAL, W_DEPTH, W_NCONS = 0.2, 1.0, 0.1, 0.5, 0.05
HAIR_NORMAL_W = 0.3    # Sapiens normals on hair are rougher
# close-ups get Sapiens maps of their own (outline, body parts, normals) at full resolution; the map's
# person mask, scaled up, is too coarse there to tell a hand from a blob around it
CLOSE_MAPS = 1         # 0: close-ups use the map's mask and no normals
CLOSE_CONTEXT = 2.0    # Sapiens sees this much more around a close-up than the close-up itself
W_CLOSE_NORMAL = 0.1
# hands are bare or gloved in nearly any footage, so their discs stay on the fitted hand surface:
# where frames disagree about a hand (blur, pose error) they can't grow a cloud around it instead
HAND_SURFACE = 1       # 0: hand discs move freely
HAND_SLACK = 0.004     # m a hand disc may sit off the hand surface (along its normal): thickness the fit misses
HAND_REACH = 0.012     # m from the nearest hand vertex: not past the fingertips
HAND_PARTS = (6, 7)    # register.PARTS: l_hand, r_hand
# the rest of the body: each disc's distance off the body (along its normal) stays near the average of its
# neighbourhood (discs nearest the same vertex and its mesh neighbours), so clothes and hair form a shell
# whose thickness changes smoothly, and single discs can't float away from it (as in ExAvatar's Laplacian)
SHELL = 0              # 1: on
SHELL_SLACK = 0.01     # m a disc may differ from its neighbourhood's distance off the body
SHELL_PULL = 0.1       # share of the excess taken back each step
# per-pixel confidence: pixels the avatar keeps failing to explain (misaligned edges, blur) count less
ROBUST = 0             # 1: on
ROBUST_C = 0.1         # colour error (0-1) at which a pixel counts half
ROBUST_FROM = 0.2      # fraction of training after which it applies (early on, everything is off)
# colour without the light (scan3d/light.py): discs keep the surface's own colour in linear light, and each
# frame gets a light on the surface normals (27 numbers), instead of colour corrections over the flat picture
LIGHT = 0              # 1: on (the colour grid, GRID_LR, is a separate switch)
SH_RIDGE = 0.1         # each frame's light is solved by least squares; this keeps its direction-dependent part modest
SH_BLEND = 0.5         # share of a frame's previous light kept when it is solved again
TINT_FRAMES = 80       # training frames sampled to find the overall tint after training
COLOR_REG, POSE_REG = 0.01, 1.0
# depth misses thin parts (ears, fingers: depth edges are dropped) and whatever no frame saw well: the fitted
# body's own surface gives them starting discs, so training has something there to shape
FILL = 0               # 1: on
FILL_GAP = 0.012       # m: body surface this far from every depth point gets discs
# per-frame warp: the fitted body is never exactly where the person is (fit error, clothes sliding, muscles),
# so each training frame gets a small, smooth correction of its own, and the frames stop pulling the shared
# avatar apart (the idea of per-frame residual deformations, as in WildGHand; our own form)
WARP = 0               # 1: on
WARP_POINTS = 400      # control points spread over the body; each vertex follows its nearest few
WARP_SCALE = 0.01      # m: corrections of about this size cost one unit of the prior
WARP_REG, WARP_SMOOTH = 1e-3, 1e-2   # prior on its size, and on differences between neighbouring control points
WARP_LR = 2e-3         # m per step the frame is shown (its own optimizer state: frames not shown stay put)
# per-frame colour corrections and pose changes: 1 = each frame's values change only when it is shown (torch's
# Adam keeps moving all of them on old momentum, so frames drift while others are trained)
FRAME_ROWS = 0
# scoring: each held-out frame's pose (and colour correction) is fitted to it with the avatar fixed before it
# is judged, as training frames get theirs; otherwise the scores mostly measure the pose fit of those frames
EVAL_POSE_STEPS = 40   # 0: judge at the registered pose
EVAL_POSE_LR = 2e-3
POSE_LR = 3e-4         # training frames' pose refinement: Adam's learning rate (a frame moves only when shown)
POSE_PASS = 0.0        # at this fraction of training, fit every training frame's pose with the avatar fixed (0: off)
POSE_PASS_STEPS = 20   # steps per frame in that pass
# growing discs: a disc the pictures want refined is split in two (smaller) only above this size,
# else copied at its size. gsplat's default is 1% of the scene scale (1 cm here), which leaves faces
# and hands at ~8 mm discs, so the size comes from the sharpest pictures instead
SPLIT_PX = 2.0         # split discs wider than this many pixels of the sharpest pictures of the body
SPLIT_MIN = 0.001      # m, but never split below this
GROW_GRAD = 0.0002     # image-plane gradient above which a disc is grown (gsplat's default)
MAX_DISCS = 1_200_000  # growth stops here (GPU memory)
GROW_HANDS = 1.0       # hand discs grow at GROW_GRAD / GROW_HANDS (small parts with fine detail: EVA, 2024)
GROW_HEAD = 1.0        # the same for the head (face, ears, hair)
CHECKPOINT_EVERY = 1000  # steps between saves of the whole training state, so a stopped run can continue
PAUSE_FILE = "PAUSE"     # put in the avatar folder (`scan3d pause NAME`): training saves its state and stops
TRAIN_LIMIT = 0          # test runs: train on only this many frames, spread over the video (0: all of them)
PROFILE = 0              # 1: time each part of a training step and of scoring (waits for the GPU at each
                         # part, so overall a little slower)
SEED = 0                 # frame order and random backgrounds; a test run repeated with another seed shows how
                         # much the scores move by chance


def apply_settings(settings: dict | None):
    """Overrides of this module's constants (`--set NAME=VALUE`), for test runs. Returns them as applied."""
    import ast
    out = {}
    for k, v in (settings or {}).items():
        if k not in globals() or not k.isupper():
            raise SystemExit(f"avatar: no setting called {k}")
        old = globals()[k]
        val = ast.literal_eval(v) if isinstance(v, str) else v
        if isinstance(old, float) and isinstance(val, int):
            val = float(val)
        if type(val) is not type(old):
            raise SystemExit(f"avatar: {k} takes a {type(old).__name__}, got {v!r}")
        globals()[k] = val
        out[k] = val
    return out
THIN = 1e-4            # m, the third disc axis: 2DGS discs are flat and the renderer ignores it, but
                       # gsplat's split scatters the halves along all three, so keep them in the disc's plane
MCAL = np.diag([1.0, -1.0, -1.0]).astype(np.float32)   # Sapiens -> camera (x right, y down, z forward)


# ------------------------------------------------------------------ small helpers
def quat_to_mat(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def mat_to_quat(R):
    """Rotation matrices (...,3,3) -> unit quaternions (w,x,y,z)."""
    m = R.reshape(-1, 3, 3)
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    cand = torch.stack([
        torch.stack([1 + t, m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], -1),
        torch.stack([m[:, 2, 1] - m[:, 1, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0]], -1),
        torch.stack([m[:, 0, 2] - m[:, 2, 0], m[:, 0, 1] + m[:, 1, 0], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], m[:, 1, 2] + m[:, 2, 1]], -1),
        torch.stack([m[:, 1, 0] - m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], -1),
    ], 1)                                                                  # (N,4 candidates,4)
    diag = torch.stack([t, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], -1)
    best = diag.argmax(-1)
    q = cand[torch.arange(len(m)), best]
    return F.normalize(q, dim=-1).view(*R.shape[:-2], 4)


def frame_from_normal(n):
    """Rotation whose third column (a 2D Gaussian's normal) is n (N,3)."""
    a = torch.where((n[:, :1].abs() > 0.9), torch.tensor([0., 1, 0], device=n.device), torch.tensor([1., 0, 0], device=n.device))
    t1 = F.normalize(torch.cross(a, n, dim=-1), dim=-1)
    t2 = torch.cross(n, t1, dim=-1)
    return torch.stack([t1, t2, n], -1)


def orthonormal(M, iters=8):
    """Nearest rotation to each 3x3 matrix (its polar factor). Newton's iteration X <- (g X + X^-T / g) / 2 with the
    inverse written out (cofactors over determinant) and scaled by g = |det X|^(-1/3) (Higham), which converges in a
    few steps even for nearly singular matrices (skinning blends of nearly opposite turns): plain arithmetic, many
    times quicker on the GPU than a batched SVD of small matrices. Matrices that flip handedness (determinant <= 0),
    or that haven't converged, go through the SVD instead."""
    X = M
    for _ in range(iters):
        r0, r1, r2 = X.unbind(-2)
        cof = torch.stack([torch.cross(r1, r2, dim=-1), torch.cross(r2, r0, dim=-1), torch.cross(r0, r1, dim=-1)], -2)
        det = (r0 * cof[..., 0, :]).sum(-1).clamp(min=1e-12)
        g = det ** (-1.0 / 3)
        X = 0.5 * (g[..., None, None] * X + cof / (g * det)[..., None, None])
    off = (torch.einsum("...ki,...kj->...ij", X, X) - torch.eye(3, device=M.device)).abs().amax((-1, -2))
    bad = (torch.det(M) <= 1e-9) | ~(off < 1e-4)
    if bad.any():
        U, _, Vh = torch.linalg.svd(M[bad])
        d = torch.det(U @ Vh)
        U = torch.cat([U[..., :2], U[..., 2:] * d[..., None, None]], -1)
        X = X.clone()
        X[bad] = U @ Vh
    return X


def quat_mul(a, b):
    """Hamilton product of quaternions (w,x,y,z): the rotation b, then a."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def knn(points, verts, k=KNN, chunk=8192):
    """Indices (N,k) and distances (N,k) of the k nearest vertices."""
    chunk = max(1, min(chunk, int(1e8 // max(len(verts), 1))))   # each distance block at most ~400 MB
    idx, dist = [], []
    for i in range(0, len(points), chunk):
        d = torch.cdist(points[i:i + chunk], verts)
        dd, ii = d.topk(k, largest=False)
        idx.append(ii); dist.append(dd)
    return torch.cat(idx), torch.cat(dist)


def knn_weights(dist):
    w = 1.0 / (dist + 0.005)
    return w / w.sum(-1, keepdim=True)


def ssim(a, b, win=11, sigma=1.5):
    """Mean SSIM of (1,3,H,W) images."""
    g = torch.exp(-((torch.arange(win, device=a.device) - win // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())
    k = (g[:, None] * g[None]).expand(3, 1, win, win)
    f = lambda x: F.conv2d(x, k, padding=win // 2, groups=3)
    ma, mb = f(a), f(b)
    va, vb, cab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ma * mb + C1) * (2 * cab + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))).mean()


def body_inputs(fit, key, dev):
    go, pose, tr = (torch.as_tensor(np.asarray(x, np.float32), device=dev) for x in fit["frames"][key][:3])
    ex = fit.get("extra", {}).get(key)
    ex = torch.zeros(33, 3, device=dev) if ex is None else torch.as_tensor(np.asarray(ex, np.float32), device=dev)
    e = fit.get("expr", {}).get(key)
    e = None if e is None else torch.as_tensor(np.asarray(e, np.float32), device=dev)
    return go.view(3), pose.view(21, 3), tr.view(3), ex.view(33, 3), e


# ------------------------------------------------------------------ data
def run_dir(subject: Path, tag=None) -> Path:
    """Where an avatar run keeps its results: avatar/, or avatar/runs/<tag>/ for a test run. The frame and
    close-up caches stay in avatar/ for all of them."""
    d = subject / "avatar" if not tag else subject / "avatar" / "runs" / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def held_out(key: str) -> bool:
    """Whether a frame is kept out of training: fixed by its name, not by its place in the list."""
    return zlib.crc32(key.encode()) % HOLDOUT == 0


def usable_keys(subject: Path, fit, sap):
    from .scene import BLEND_MAX, load_scene
    scene = load_scene(subject)
    used = fit.get("used")
    return [k for i, k in enumerate(fit["frames"]) if (used is None or bool(used[i])) and k in sap
            and not (k in scene and scene[k][1] > BLEND_MAX)], scene


@torch.no_grad()
def build_data(subject: Path, fit, model, log=print):
    """Per-frame crops, masks, Sapiens normals and depth at map resolution; cached in avatar/data.pt."""
    out = subject / "avatar" / "data.pt"
    sap = load_sapiens(subject)
    keys, scene = usable_keys(subject, fit, sap)
    frames = {}
    if out.exists():
        data = torch.load(out, weights_only=False)
        if data["keys"] == keys:
            return data
        # a frame's data doesn't depend on the registered pose: keep what's there, add the new ones
        frames = {k: v for k, v in data["frames"].items() if k in keys}
        log(f"avatar: the usable frames changed; reusing {len(frames)}, adding {len(set(keys) - set(frames))}")
    out.parent.mkdir(exist_ok=True)
    from .camera import _pointmap_model
    from .scene import limit_held
    from .texture import read_frames
    dev = model.v_template.device.type
    pm = _pointmap_model(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    betas = torch.as_tensor(np.asarray(fit["betas"], np.float32), device=dev)[None]
    offs = fit.get("offsets"); offs = None if offs is None else torch.as_tensor(offs, device=dev).float()
    h, w = H // STORE, W // STORE
    t0 = time.time()
    for f in sorted((subject / "obs").glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        video = json.loads(f.with_suffix(".json").read_text())["video"]
        size = [float(x) for x in d["size"]]
        sq = {int(fr): d["sq"][j] for j, fr in enumerate(d["frame"])}
        want = [int(k.rsplit(":", 1)[1]) for k in keys if k.rsplit(":", 1)[0] == f.stem and k not in frames]
        if not want:
            continue
        for fr, bgr in read_frames(video, want):
            key = f"{f.stem}:{fr}"
            M = crop_affine(sq[fr])
            crop = cv2.warpAffine(bgr, M, (W, H), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_CUBIC)
            x = torch.as_tensor(crop[..., ::-1].copy(), device=dev).permute(2, 0, 1)[None].float() / 255
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                o = pm(pixel_values=(x - mean) / std)
            Z = F.interpolate(o.pointmaps.float()[:, 2:3], (h, w), mode="bilinear", align_corners=False)[0, 0]
            img = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1].copy()
            A, nmap, seg, kp = sap[key]
            P = target_person(seg, kp)
            held = scene[key][0] if key in scene else None
            unknown = ~in_frame(A, seg.shape, size)
            if held is not None:
                unknown |= limit_held(held, P, kp) & ~P
            fo = frame_focal(fit, key, size)
            K = np.array([[A[0, 0] * fo, A[0, 1] * fo, A[0, 0] * size[0] / 2 + A[0, 1] * size[1] / 2 + A[0, 2]],
                          [A[1, 0] * fo, A[1, 1] * fo, A[1, 0] * size[0] / 2 + A[1, 1] * size[1] / 2 + A[1, 2]],
                          [0, 0, 1]], np.float32)
            frames[key] = dict(img=torch.as_tensor(img), seg=torch.as_tensor(seg), person=torch.as_tensor(P),
                               unknown=torch.as_tensor(unknown),
                               normal=torch.as_tensor(np.round(nmap * 127).astype(np.int8)),
                               depth=Z.half().cpu(), K=torch.as_tensor(K))   # relative depth, see align_depth
        log(f"avatar data: {len(frames)} frames of {f.stem} in {time.time() - t0:.0f}s")
    del pm
    torch.cuda.empty_cache()
    keys = [k for k in keys if k in frames]
    test = [k for k in keys if held_out(k)]
    data = dict(keys=keys, test=test, train=[k for k in keys if k not in test], frames=frames, size=(h, w))
    torch.save(data, out)
    log(f"avatar data: {len(keys)} frames ({len(test)} held out)")
    return data


def region_boxes(kp, conf=0.3):
    """Square boxes around the face and each hand from Sapiens keypoints (map px):
    {name: (centre (2,), side)}."""
    from .hands import MIN_SEEN, SAP_IDS
    from .sapiens import KP
    face = [KP[n] for n in ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "tip_of_chin",
                            "l_outer_eye", "r_outer_eye")]
    out = {}
    for name, ids, scale, need in (("face", face, 2.2, 4), ("l_hand", SAP_IDS["left"], 1.5, MIN_SEEN),
                                   ("r_hand", SAP_IDS["right"], 1.5, MIN_SEEN)):
        q = kp[ids]
        q = q[q[:, 2] > conf, :2]
        if len(q) < need:
            continue
        lo, hi = q.min(0), q.max(0)
        out[name] = ((lo + hi) / 2, scale * max(float((hi - lo).max()), 4.0))
    return out


def build_patches(subject: Path, data, fit, log=print):
    """Full-resolution close-ups of the face and hands, cut straight from the video where the
    training map shrinks them; cached in avatar/patches.pt. Each has its own camera matrix, so
    the avatar renders into it like into any other picture."""
    out = subject / "avatar" / "patches.pt"
    cached = torch.load(out, weights_only=False) if out.exists() else {}
    from .texture import read_frames
    sap = load_sapiens(subject)
    h, w = data["size"]
    patches, t0, done = {}, time.time(), 0
    for f in sorted((subject / "obs").glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        video = json.loads(f.with_suffix(".json").read_text())["video"]
        size = [float(x) for x in d["size"]]
        want = {}
        for k in data["keys"]:
            stem, fr = k.rsplit(":", 1)
            if stem != f.stem:
                continue
            fo = frame_focal(fit, k, size)
            if k in cached and abs(cached[k][0] - fo) < 1e-3 * fo:     # cut before with the same camera
                patches[k] = cached[k]
                continue
            A, kp = sap[k][0], sap[k][3]
            s = float(np.sqrt(abs(np.linalg.det(A[:, :2]))))              # map px per frame px
            cuts = []
            for name, (c, side) in region_boxes(kp).items():
                n = int(np.clip(round(side / s), PATCH_MIN, PATCH))
                if side >= 8 and n / side >= PATCH_GAIN:
                    cuts.append((name, c, side, n))
            if cuts:
                want[int(fr)] = (k, A, s, cuts)
            else:
                patches[k] = (fo, [])
        if not want:
            continue
        for fr, bgr in read_frames(video, sorted(want)):
            k, A, s, cuts = want[fr]
            fo = frame_focal(fit, k, size)
            Ai = cv2.invertAffineTransform(A.astype(np.float64))
            fd = data["frames"][k]
            lst = []
            for name, c, side, n in cuts:
                side_f = side / s
                x0, y0 = Ai[:, :2] @ c + Ai[:, 2] - side_f / 2                 # corner, frame px
                r = n / side_f                                               # patch px per frame px
                M = np.float32([[r, 0, -x0 * r], [0, r, -y0 * r]])
                img = cv2.warpAffine(bgr, M, (n, n), flags=cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
                inside = cv2.warpAffine(np.ones(bgr.shape[:2], np.uint8), M, (n, n), flags=cv2.INTER_NEAREST,
                                        borderValue=0)
                Mpm = np.concatenate([A[:, :2] / r, (A[:, :2] @ np.array([x0, y0]) + A[:, 2])[:, None]], 1)
                warp = lambda m, v, fl: cv2.warpAffine(m, Mpm, (n, n), flags=fl | cv2.WARP_INVERSE_MAP, borderValue=v)
                person = warp(fd["person"].numpy().astype(np.uint8) * 255, 0, cv2.INTER_LINEAR)   # soft edge
                unknown = (warp(fd["unknown"].numpy().astype(np.uint8), 1, cv2.INTER_NEAREST) > 0) | (inside == 0)
                K = np.array([[fo * r, 0, (size[0] / 2 - x0) * r], [0, fo * r, (size[1] / 2 - y0) * r], [0, 0, 1]],
                             np.float32)
                gaff = np.diag([2 / (w - 1), 2 / (h - 1)]) @ Mpm
                gaff[:, 2] -= 1
                lst.append(dict(kind=name, gain=n / side, img=torch.as_tensor(img[..., ::-1].copy()),
                                person=torch.as_tensor(person), unknown=torch.as_tensor(unknown),
                                K=torch.as_tensor(K), gaff=torch.as_tensor(gaff.astype(np.float32))))
            patches[k] = (fo, lst)
            done += 1
        log(f"avatar close-ups: cut from {done} frames of {f.stem} in {time.time() - t0:.0f}s")
    if done or set(cached) != set(patches):
        torch.save({**cached, **patches}, out)       # keep frames not used now, for later runs
    return {k: v[1] for k, v in patches.items()}


@torch.no_grad()
def build_patch_maps(subject: Path, data, patches, log=print):
    """Sapiens' outline, body parts and normals for every close-up, from a crop of the full-resolution
    frame around it (with context), resampled onto the close-up's pixels; cached in avatar/patch_maps.pt
    and added to the close-ups' dicts (fg, seg, normal)."""
    from .sapiens import _model
    from .texture import read_frames
    out = subject / "avatar" / "patch_maps.pt"
    cached = torch.load(out, weights_only=False) if out.exists() else {}
    sig = lambda pt: (pt["kind"], tuple(np.round(pt["K"].numpy().ravel(), 3)))     # same cut
    todo = {k: lst for k, lst in patches.items()
            if lst and not (k in cached and [sig(p) for p in lst] == cached[k][0])}
    if todo:
        dev = "cuda"
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        sap = load_sapiens(subject)
        m_seg, m_nrm = _model("seg", dev), _model("normal", dev)
        t0, done = time.time(), 0
        for f in sorted((subject / "obs").glob("*.npz")):
            want = {int(k.rsplit(":", 1)[1]): k for k in todo if k.rsplit(":", 1)[0] == f.stem}
            if not want:
                continue
            video = json.loads(f.with_suffix(".json").read_text())["video"]
            for fr, bgr in read_frames(video, sorted(want)):
                k = want[fr]
                maps = []
                for pt in todo[k]:
                    n = pt["img"].shape[0]
                    pm = pt["person"].numpy()
                    corner, r = _patch_frame(pt, sap[k][0], data["size"])
                    side_f = n / r
                    c = corner + side_f / 2
                    s = side_f * CLOSE_CONTEXT
                    Mc = crop_affine((c[0] - s / 2, c[1] - s / 2, c[0] + s / 2, c[1] + s / 2), margin=1.0)
                    crop = cv2.warpAffine(bgr, Mc, (W, H), flags=cv2.INTER_AREA if Mc[0, 0] < 1 else cv2.INTER_CUBIC,
                                          borderMode=cv2.BORDER_REPLICATE)
                    x = torch.as_tensor(crop[..., ::-1].copy(), device=dev).permute(2, 0, 1)[None].float() / 255
                    x = (x - mean) / std
                    with torch.autocast(dev, dtype=torch.bfloat16):
                        lg, nm = m_seg(pixel_values=x).logits.float(), m_nrm(pixel_values=x).normals.float()
                    lg = F.interpolate(lg, (H, W), mode="bilinear", align_corners=False)[0]
                    nm = F.normalize(F.interpolate(nm, (H, W), mode="bilinear", align_corners=False), dim=1)[0]
                    fg = (1 - lg.softmax(0)[0]).cpu().numpy()
                    seg = lg.argmax(0).byte().cpu().numpy()
                    nm = np.ascontiguousarray(nm.permute(1, 2, 0).cpu().numpy())
                    # close-up px -> crop px: frame = px / r + corner, crop = Mc @ frame
                    Mpc = np.float32([[Mc[0, 0] / r, 0, Mc[0, 0] * corner[0] + Mc[0, 2]],
                                      [0, Mc[1, 1] / r, Mc[1, 1] * corner[1] + Mc[1, 2]]])
                    back = lambda a, fl: cv2.warpAffine(a, Mpc, (n, n), flags=fl | cv2.WARP_INVERSE_MAP,
                                                        borderMode=cv2.BORDER_REPLICATE)
                    fg_p = back(fg, cv2.INTER_LINEAR)
                    seg_p = back(seg, cv2.INTER_NEAREST)
                    nm_p = back(nm, cv2.INTER_LINEAR)
                    nm_p /= np.linalg.norm(nm_p, axis=-1, keepdims=True).clip(1e-6)
                    # only the tracked person: Sapiens' outline where the map's mask (a little widened) has them
                    grow = max(3, int(round(3 * pt["gain"])))
                    near = cv2.dilate((pm > 127).astype(np.uint8), np.ones((2 * grow + 1,) * 2, np.uint8)) > 0
                    fg_p = fg_p * near
                    maps.append(dict(fg=torch.as_tensor(np.round(fg_p * 255).astype(np.uint8)),
                                     seg=torch.as_tensor(np.where(near, seg_p, 0).astype(np.uint8)),
                                     normal=torch.as_tensor(np.round(nm_p * 127).astype(np.int8))))
                cached[k] = ([sig(p) for p in todo[k]], maps)
                done += 1
                if done % 50 == 0:
                    log(f"avatar close-up maps: {done} of {len(todo)} frames, {time.time() - t0:.0f}s")
            log(f"avatar close-up maps: {done} frames of {f.stem} in {time.time() - t0:.0f}s")
        del m_seg, m_nrm
        torch.cuda.empty_cache()
        torch.save(cached, out)
    for k, lst in patches.items():
        if lst and k in cached:
            for pt, mp in zip(lst, cached[k][1]):
                pt.update(mp)
    return patches


def _patch_frame(pt, A, size):
    """(corner in frame px, close-up px per frame px) of a close-up. Its `gaff` takes close-up px to the
    map's [-1, 1] coordinates; undone, that is close-up px -> map px = [A_lin / r, A_lin @ corner + A_t],
    with A the frame -> map affine."""
    h, w = size
    g = pt["gaff"].numpy().astype(np.float64).copy()
    g[:, 2] += 1
    Mpm = np.diag([(w - 1) / 2, (h - 1) / 2]) @ g
    A = np.asarray(A, np.float64)
    r = float(np.sqrt(abs(np.linalg.det(A[:, :2])) / abs(np.linalg.det(Mpm[:, :2]))))
    corner = np.linalg.solve(A[:, :2], Mpm[:, 2] - A[:, 2])
    return corner, r


def patch_tensors(pt, dev, maps=None):
    valid = (~pt["unknown"].to(dev)).float()
    out = dict(img=pt["img"].to(dev).float() / 255, valid=valid, K=pt["K"].to(dev), gaff=pt["gaff"].to(dev))
    if (CLOSE_MAPS if maps is None else maps) and "fg" in pt:
        person = (pt["fg"].to(dev).float() / 255 > 0.5).float()
        seg = pt["seg"].to(dev).long()
        nw = torch.ones_like(person)
        nw[torch.isin(seg, torch.tensor(HAIR_IDS, device=dev))] = HAIR_NORMAL_W
        out.update(person=person, sure=valid, seg=seg, nw=nw * person * valid,
                   normal=F.normalize(pt["normal"].to(dev).float() @ torch.as_tensor(MCAL, device=dev).T, dim=-1))
    else:
        pm = pt["person"].to(dev).float() / 255
        sure = ((pm < 0.05) | (pm > 0.95)).float()      # the mask comes from the map: skip its blurred edge
        out.update(person=(pm > 0.5).float(), sure=valid * sure)
    return out


def patch_losses(out, t, cm, bg, grid=None, use_lpips=False, robust=False, sh=None):
    rgb, alpha = out[0][0, ..., :3], out[1][0]
    if sh is not None:
        rgb = lit(rgb, alpha, frame_normals(out, t), sh)
    pred = apply_color(rgb, alpha, cm)
    if grid is not None:
        pred = apply_grid(grid, pred, alpha, t["gaff"])
    pred = pred + (1 - alpha) * bg
    gt = t["img"] * t["person"][..., None] + bg * (1 - t["person"][..., None])
    v = t["sure"][..., None]
    a_, b_ = (pred * v).permute(2, 0, 1)[None], (gt * v).permute(2, 0, 1)[None]
    cw = colour_weights(t, v, sh is not None)
    L = dict(l1=robust_l1(pred, gt, cw) if robust else ((pred - gt).abs() * cw).sum() / cw.sum().clamp(min=1),
             ssim=1 - ssim(a_, b_),
             mask=((alpha[..., 0] - t["person"]).abs() * t["sure"]).sum() / t["sure"].sum().clamp(min=1))
    if use_lpips:
        L["lpips"] = lpips_net(pred.device)(a_, b_, normalize=True).mean()
    if "normal" in t:
        rn, nw = out[2][0], t["nw"]
        L["normal"] = (nw * (1 - (rn * t["normal"]).sum(-1))).sum() / nw.sum().clamp(min=1)
    return L, pred


@torch.no_grad()
def align_depth(data, fit, model, log=print):
    """Sapiens depth is relative: scale each frame's so the visible skin lies on the fitted body.
    The face is used when enough of it shows (the body fit is best there), else all skin;
    frames where depth and body still disagree are left out of depth init and loss."""
    dev = model.v_template.device
    betas = torch.as_tensor(np.asarray(fit["betas"], np.float32), device=dev)[None]
    offs = fit.get("offsets"); offs = None if offs is None else torch.as_tensor(offs, device=dev).float()
    h, w = data["size"]
    face_id = torch.tensor([CLASSES.index("Face_Neck")], device=dev)
    skin_ids = torch.tensor(SKIN_IDS, device=dev)
    spreads = []
    for key in data["keys"]:
        fr = data["frames"][key]
        if fr.get("depth") is None:
            fr["dscale"], fr["depth_ok"], fr["spread"] = float("nan"), False, float("inf")
            spreads.append(float("inf"))
            continue
        Z = fr["depth"].to(dev).float().view(-1)
        go, pose, tr, ex, e = body_inputs(fit, key, dev)
        V = model(betas, go[None], pose[None], tr[None], ex[None], offs,
                  expr=None if e is None else e[None]).vertices[0]
        uv = (V @ fr["K"].to(dev).T)[:, :2] / V[:, 2:3]
        ui, vi = uv[:, 0].round().long(), uv[:, 1].round().long()
        inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h) & (V[:, 2] > 0.1)
        pix = vi.clamp(0, h - 1) * w + ui.clamp(0, w - 1)
        zbuf = torch.full((h * w,), 1e9, device=dev)
        zbuf.scatter_reduce_(0, pix[inside], V[inside, 2], reduce="amin")
        seg, P = fr["seg"].to(dev).view(-1), fr["person"].to(dev).view(-1)
        vis = inside & (V[:, 2] <= zbuf[pix] + 0.01) & (Z[pix] > 1e-3) & P[pix]
        scale, spread = float("nan"), float("inf")
        for ids, n_min in ((face_id, 100), (skin_ids, 50)):
            m = vis & torch.isin(seg[pix], ids)
            if m.sum() >= n_min:
                zb, zs = V[m, 2], Z[pix[m]]
                scale = float((zb / zs).median())
                spread = float((zb - scale * zs).abs().median())
                break
        fr["dscale"], fr["depth_ok"], fr["spread"] = scale, spread < DEPTH_SPREAD_MAX, spread
        spreads.append(spread)
    sp = np.array(spreads)
    log(f"avatar: depth agrees with the body in {int((sp < DEPTH_SPREAD_MAX).sum())} of {len(sp)} frames "
        f"(median spread {np.median(sp[np.isfinite(sp)]) * 100:.1f} cm)")


# ------------------------------------------------------------------ body carrying
def part_tables(model: SMPLXLite):
    """Body part of every vertex (the parts registration uses) and which Sapiens classes each
    part may show up as: (V,) long, (29,P) bool. Clothing and hair may cover several parts."""
    from .register import PARTS
    names = list(PARTS)
    jpart = torch.full((model.weights.shape[1],), -1, dtype=torch.long)
    allow = torch.zeros(len(CLASSES), len(PARTS), dtype=torch.bool)
    for pi, (js, cls) in enumerate(PARTS.values()):
        jpart[js] = pi
        for c in cls:
            allow[CLASSES.index(c), pi] = True
    # long hair falls over the shoulders and back; loose garments can cover anything
    allow[CLASSES.index("Hair"), [names.index(n) for n in ("head", "torso", "l_uarm", "r_uarm")]] = True
    allow[CLASSES.index("Apparel")] = True
    return jpart[model.weights.argmax(1).cpu()], allow


class _Blend(torch.autograd.Function):
    """Rows of X (one per body vertex) blended per disc by a fixed sparse matrix S (discs x vertices). Same as
    gathering the 4 neighbours and weighting them, but the gradient goes back through S's transpose: the
    gather's own backward adds hundreds of discs into each vertex one after another, and was most of a step."""

    @staticmethod
    def forward(ctx, X, S, St):
        ctx.St = St
        return torch.sparse.mm(S, X)

    @staticmethod
    def backward(ctx, G):
        return torch.sparse.mm(ctx.St, G.contiguous()), None, None


def blend_matrices(idx, wts, n_verts):
    """S (discs x vertices) and its transpose, as CSR, for _Blend."""
    n, k = idx.shape
    rows = torch.arange(n, device=idx.device).repeat_interleave(k)
    S = torch.sparse_coo_tensor(torch.stack([rows, idx.reshape(-1)]), wts.reshape(-1).float(), (n, n_verts))
    S = S.coalesce()
    return S.to_sparse_csr(), S.t().coalesce().to_sparse_csr()


class Carrier:
    """Moves rest-pose points and discs into a frame along with the fitted body."""

    def __init__(self, model: SMPLXLite, betas, offsets):
        self.model, self.betas, self.offsets = model, betas, offsets
        dev = betas.device
        z = torch.zeros(1, 3, device=dev)
        o = model(betas, z, torch.zeros(1, 21, 3, device=dev), z, None, offsets, lbs=True)
        self.v_canon = o.v_unposed[0]                      # rest pose, neutral face
        f = torch.as_tensor(np.asarray(model.faces), device=dev)
        v = self.v_canon
        fn = torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=1)
        self.n_canon = F.normalize(torch.zeros_like(v).index_add_(0, f.reshape(-1), fn.repeat_interleave(3, 0)), dim=1)
        e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        e = torch.unique(torch.cat([e, e.flip(1)]), dim=0)
        self.adj = torch.sparse_coo_tensor(e.T, torch.ones(len(e), device=dev), (len(v), len(v))).coalesce()
        self.vpart, self.allow = part_tables(model)
        self.vpart, self.allow = self.vpart.to(dev), self.allow.to(dev)

    def body(self, go, pose, tr, ex, expr):
        o = self.model(self.betas, go[None], pose[None], tr[None], ex[None], self.offsets,
                       expr=None if expr is None else expr[None], lbs=True)
        Tv = o.Tv[0]
        # disc orientation follows the nearest vertex's rotation; no gradient through the SVD
        # (its gradient is undefined for rotations, whose singular values are all equal)
        R = orthonormal(Tv[:, :3, :3].detach())
        return dict(V=o.vertices[0], Tv=Tv, R=R, qR=mat_to_quat(R), delta=o.v_unposed[0] - self.v_canon)

    @staticmethod
    def carry(b, means, quats, idx, wts, blend=None):
        """`blend`: blend_matrices(idx, wts, ...), for a faster gradient with many discs."""
        if blend is None:
            T = torch.einsum("nk,nkij->nij", wts, b["Tv"][idx])
            dl = torch.einsum("nk,nkc->nc", wts, b["delta"][idx])
        else:
            Tv = b["Tv"]
            X = _Blend.apply(torch.cat([Tv.reshape(len(Tv), 16), b["delta"]], 1), *blend)
            T, dl = X[:, :16].reshape(-1, 4, 4), X[:, 16:]
        xr = means + dl
        # written out rather than as batched 3x3 products: those go to a general matrix-multiply kernel built for
        # large matrices, whose backward was half of a step's time
        x = (T[:, :3, :3] * xr[:, None, :]).sum(-1) + T[:, :3, 3]
        if quats is None:
            return x, None
        qR = b["qR"] if "qR" in b else mat_to_quat(b["R"])
        q = quat_mul(qR[idx[:, 0]], F.normalize(quats, dim=-1))   # the disc's turn, then its vertex's
        return x, q

    @staticmethod
    def uncarry(b, x, n, idx, wts):
        """Frame points (and normals) back to the rest pose."""
        T = torch.einsum("nk,nkij->nij", wts, b["Tv"][idx])
        xr = torch.linalg.solve(T[:, :3, :3], (x - T[:, :3, 3])[..., None])[..., 0]
        xc = xr - torch.einsum("nk,nkc->nc", wts, b["delta"][idx])
        nc = None if n is None else torch.einsum("nji,nj->ni", b["R"][idx[:, 0]], n)
        return xc, nc


@torch.no_grad()
def init_points(data, fit, car: Carrier, log=print):
    """Merged rest-pose point cloud (positions, colours, normals) from every training frame's depth."""
    dev = car.v_canon.device
    h, w = data["size"]
    ys, xs = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    Mc = torch.as_tensor(MCAL, device=dev)
    P_all, C_all, N_all, I_all = [], [], [], []
    gen = torch.Generator(device=dev).manual_seed(0)
    for key in data["train"]:
        fr = data["frames"][key]
        if not fr["depth_ok"]:
            continue
        P = cv2.erode(fr["person"].numpy().astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        m = torch.as_tensor(P, device=dev) & ~fr["unknown"].to(dev)
        Z = fr["depth"].to(dev).float() * fr["dscale"]
        m &= Z > 0.1
        step = torch.zeros_like(Z)
        step[:, 1:] = (Z[:, 1:] - Z[:, :-1]).abs(); step[1:] = torch.maximum(step[1:], (Z[1:] - Z[:-1]).abs())
        m &= F.max_pool2d(step[None, None], 3, 1, 1)[0, 0] < MAX_DEPTH_STEP
        K = fr["K"].to(dev)
        z = Z[m]
        x = (xs[m] - K[0, 2]) / K[0, 0] * z
        y = (ys[m] - K[1, 2]) / K[1, 1] * z
        pts = torch.stack([x, y, z], -1)
        col = fr["img"].to(dev)[m].float() / 255
        nrm = F.normalize(fr["normal"].to(dev)[m].float() @ Mc.T, dim=-1)
        if len(pts) > PTS_PER_FRAME:
            sel = torch.randperm(len(pts), device=dev, generator=gen)[:PTS_PER_FRAME]
            pts, col, nrm = pts[sel], col[sel], nrm[sel]
        b = car.body(*body_inputs(fit, key, dev))
        idx, dist = knn(pts, b["V"])
        near = dist[:, 0] < MAX_BODY_DIST
        pts, col, nrm, idx, dist = pts[near], col[near], nrm[near], idx[near], dist[near]
        xc, nc = Carrier.uncarry(b, pts, nrm, idx, knn_weights(dist))
        P_all.append(xc); C_all.append(col); N_all.append(nc)
        I_all.append(torch.full((len(xc),), len(I_all), device=dev))
    X, C, N, I = torch.cat(P_all), torch.cat(C_all), torch.cat(N_all), torch.cat(I_all)
    # keep what several frames agree on (each frame's errors put its points elsewhere)
    big = torch.floor(X / AGREE_CELL).long()
    _, binv = torch.unique(big, dim=0, return_inverse=True)
    pairs = torch.unique(torch.stack([binv, I], 1), dim=0)
    nfr = torch.bincount(pairs[:, 0], minlength=int(binv.max()) + 1)
    keep = nfr[binv] >= AGREE_MIN
    log(f"avatar: {int(keep.sum())} of {len(X)} depth points are confirmed by {AGREE_MIN}+ frames")
    X, C, N = X[keep], C[keep], N[keep]
    cell = torch.floor(X / VOXEL).long()
    _, inv, cnt = torch.unique(cell, dim=0, return_inverse=True, return_counts=True)
    m = len(cnt)
    avg = lambda a: torch.zeros(m, a.shape[1], device=dev).index_add_(0, inv, a) / cnt[:, None]
    X, C, N = avg(X), avg(C), F.normalize(avg(N), dim=-1)
    log(f"avatar: point cloud of {m} points from {len(P_all)} frames")
    return X, C, N, cnt


@torch.no_grad()
def surface_fill(X, C, N, car: Carrier, log=print):
    """Discs on the fitted body's rest-pose surface where the depth point cloud left it bare (one per VOXEL
    square), coloured like the nearest depth points; appended to (X, C, N)."""
    dev = X.device
    v, f = car.v_canon, torch.as_tensor(np.asarray(car.model.faces), device=dev)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = torch.cross(b - a, c - a, dim=1).norm(dim=1) / 2
    n = int(float(area.sum()) / VOXEL ** 2)
    gen = torch.Generator(device=dev).manual_seed(0)
    fi = torch.multinomial(area, n, replacement=True, generator=gen)
    r1, r2 = torch.rand(n, device=dev, generator=gen).sqrt(), torch.rand(n, device=dev, generator=gen)
    w = torch.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    P = (w[:, :, None] * torch.stack([a[fi], b[fi], c[fi]], 1)).sum(1)
    Pn = F.normalize((w[:, :, None] * car.n_canon[f[fi]]).sum(1), dim=1)
    near, dist = knn(P, X, k=4)
    bare = dist[:, 0] > FILL_GAP
    col = C[near[bare]].mean(1)                           # the nearest depth points' colour
    log(f"avatar: {int(bare.sum())} of {n} body-surface discs added where depth left the body bare")
    return torch.cat([X, P[bare]]), torch.cat([C, col]), torch.cat([N, Pn[bare]])


# ------------------------------------------------------------------ the avatar
class Avatar:
    def __init__(self, X, C, N, dev):
        n = len(X)
        R = frame_from_normal(N)
        self.params = torch.nn.ParameterDict({
            "means": torch.nn.Parameter(X.clone()),
            "scales": torch.nn.Parameter(torch.log(torch.tensor([VOXEL * 0.8, VOXEL * 0.8, THIN],
                                                                 device=dev)).repeat(n, 1)),
            "quats": torch.nn.Parameter(mat_to_quat(R)),
            "opacities": torch.nn.Parameter(torch.full((n,), 0.5, device=dev).logit()),
            "colors": torch.nn.Parameter((to_linear(C).clamp(0.002, 0.98) if LIGHT else C.clamp(0.02, 0.98)).logit()),
        })

    def place(self, car: Carrier, b):
        """Disc centres and turns in the frame of body b."""
        idx, wts = self.nn
        return car.carry(b, self.params["means"], self.params["quats"], idx, wts, self.blend)

    def render(self, car: Carrier, b, K, size, bg, parts=False, xq=None, **kw):
        """Colour (channels 0-2), then with parts=True one channel per body part, then depth (last).
        `xq`: place(car, b) if already worked out (a close-up of the same frame)."""
        gsplat_env.prepare()
        from gsplat import rasterization_2dgs
        p = self.params
        x, q = self.place(car, b) if xq is None else xq
        h, w = size
        col = torch.sigmoid(p["colors"])
        if parts:   # (with depth 18 channels, which the rasterizer pads to 32: measured, still quicker than 2 draws)
            col = torch.cat([col, F.one_hot(self.part, car.allow.shape[1]).float()], -1)
        return rasterization_2dgs(x, q, torch.exp(p["scales"]), torch.sigmoid(p["opacities"]),
                                  col[None], torch.eye(4, device=x.device)[None], K[None],
                                  w, h, render_mode="RGB+ED", **kw)   # black background: composite later

    def update_nn(self, car: Carrier):
        idx, dist = knn(self.params["means"].detach(), car.v_canon)
        self.nn = (idx, knn_weights(dist))
        self.blend = blend_matrices(*self.nn, len(car.v_canon))
        self.part = car.vpart[idx[:, 0]]                    # the nearest vertex's body part


@torch.no_grad()
def keep_on_hands(av: Avatar, car: Carrier):
    """Puts hand discs back within HAND_SLACK of the fitted hand surface (along its normal) and within
    HAND_REACH of their nearest hand vertex (along it), in the rest pose."""
    idx = av.nn[0][:, 0]
    hand = torch.isin(car.vpart[idx], torch.tensor(HAND_PARTS, device=idx.device))
    if not hand.any():
        return
    m = av.params["means"]
    v, n = car.v_canon[idx[hand]], car.n_canon[idx[hand]]
    d = m[hand] - v
    dn = (d * n).sum(-1, keepdim=True)
    dt = d - dn * n
    dt = dt * (HAND_REACH / dt.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1)
    m[hand] = v + dt + dn.clamp(-HAND_SLACK, HAND_SLACK) * n


@torch.no_grad()
def keep_on_shell(av: Avatar, car: Carrier):
    """Moves each disc (hands aside) part of the way back toward its neighbourhood's distance off the body,
    where it is further than SHELL_SLACK from it. Neighbourhood: discs nearest the same body vertex or one of
    its mesh neighbours, weighted by opacity."""
    idx = av.nn[0][:, 0]
    m = av.params["means"]
    v, n = car.v_canon[idx], car.n_canon[idx]
    dn = ((m - v) * n).sum(-1)
    w = torch.sigmoid(av.params["opacities"])
    nv = len(car.v_canon)
    sw = torch.zeros(nv, device=m.device).index_add_(0, idx, w)
    sd = torch.zeros(nv, device=m.device).index_add_(0, idx, w * dn)
    sw = sw + torch.sparse.mm(car.adj, sw[:, None])[:, 0]
    sd = sd + torch.sparse.mm(car.adj, sd[:, None])[:, 0]
    ref = (sd / sw.clamp(min=1e-6))[idx]
    e = dn - ref
    excess = e.sign() * (e.abs() - SHELL_SLACK).clamp(min=0)
    excess[torch.isin(car.vpart[idx], torch.tensor(HAND_PARTS, device=idx.device))] = 0
    m -= SHELL_PULL * excess[:, None] * n


@torch.no_grad()
def shell_offsets(av: Avatar, car: Carrier):
    """How far each disc is from its neighbourhood's distance off the body (m), as keep_on_shell sees it."""
    idx = av.nn[0][:, 0]
    m = av.params["means"]
    dn = ((m - car.v_canon[idx]) * car.n_canon[idx]).sum(-1)
    w = torch.sigmoid(av.params["opacities"])
    nv = len(car.v_canon)
    sw = torch.zeros(nv, device=m.device).index_add_(0, idx, w)
    sd = torch.zeros(nv, device=m.device).index_add_(0, idx, w * dn)
    sw = sw + torch.sparse.mm(car.adj, sw[:, None])[:, 0]
    sd = sd + torch.sparse.mm(car.adj, sd[:, None])[:, 0]
    return (dn - (sd / sw.clamp(min=1e-6))[idx]).abs()


@torch.no_grad()
def hand_offsets(av: Avatar, car: Carrier):
    """Distance (m) of every hand disc from the fitted hand surface along its normal, rest pose."""
    idx = av.nn[0][:, 0]
    hand = torch.isin(car.vpart[idx], torch.tensor(HAND_PARTS, device=idx.device))
    d = av.params["means"][hand] - car.v_canon[idx[hand]]
    return (d * car.n_canon[idx[hand]]).sum(-1).abs()


@torch.no_grad()
def finest_pixel(data, patches, base, car: Carrier, keys):
    """Metres of body per pixel in the sharpest pictures (10th percentile over the training maps and
    close-ups): finer discs than about this can't be told apart in any picture."""
    sizes = []
    for k in keys:
        z = float(car.body(*base[k])["V"][:, 2].median())
        for K in [data["frames"][k]["K"]] + [p["K"] for p in patches.get(k, [])]:
            sizes.append(z / float(K[0, 0]))
    return float(np.percentile(sizes, 10))


def frame_tensors(fr, dev):
    nrm = F.normalize(fr["normal"].to(dev).float() @ torch.as_tensor(MCAL, device=dev).T, dim=-1)
    seg = fr["seg"].to(dev)
    nw = torch.ones_like(seg, dtype=torch.float32)
    nw[torch.isin(seg, torch.tensor(HAIR_IDS, device=dev))] = HAIR_NORMAL_W
    person = fr["person"].to(dev)
    valid = ~fr["unknown"].to(dev)
    return dict(img=fr["img"].to(dev).float() / 255, person=person.float(), valid=valid.float(), seg=seg.long(),
                normal=nrm, nw=nw * person * valid,
                depth=fr["depth"].to(dev).float() * fr["dscale"] if fr.get("depth_ok") else None,
                K=fr["K"].to(dev))


def apply_color(rgb, alpha, cm):
    """Per-frame colour correction on a premultiplied render."""
    return rgb @ cm[:, :3].T + alpha * cm[:, 3]


def grid_identity(n, dev):
    """n per-frame colour grids, each a 3x4 colour transform per (brightness, row, column) cell."""
    eye = torch.cat([torch.eye(3), torch.zeros(3, 1)], 1).reshape(12, 1, 1, 1)
    return eye.expand(12, *GRID).repeat(n, 1, 1, 1, 1).to(dev).contiguous()


def apply_grid(g, img, alpha, xy=None):
    """Per-frame colour grid (12,D,Hg,Wg) on a premultiplied image: each pixel gets the 3x4
    transform interpolated at its position and brightness, so light that varies across the
    picture (spotlights, coloured washes) is explained here, not baked into the person."""
    h, w = img.shape[:2]
    lum = ((img.detach() / alpha.detach().clamp(min=1e-3)).clamp(0, 1)
           @ torch.tensor([0.299, 0.587, 0.114], device=img.device))
    if xy is None:
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h, device=img.device),
                                torch.linspace(-1, 1, w, device=img.device), indexing="ij")
    else:   # a close-up: xy (2,3) takes its pixels to the frame's [-1, 1] picture coordinates
        yy, xx = torch.meshgrid(torch.arange(h, device=img.device, dtype=torch.float32),
                                torch.arange(w, device=img.device, dtype=torch.float32), indexing="ij")
        xs = xy[0, 0] * xx + xy[0, 1] * yy + xy[0, 2]
        ys = xy[1, 0] * xx + xy[1, 1] * yy + xy[1, 2]
    coords = torch.stack([xs, ys, lum * 2 - 1], -1)[None, None]              # (1,1,h,w,3)
    A = F.grid_sample(g[None], coords, align_corners=True, padding_mode="border")[0, :, 0]
    A = A.permute(1, 2, 0).reshape(h, w, 3, 4)
    return (A[..., :3] @ img[..., None])[..., 0] + alpha * A[..., 3]


def grid_tv(g):
    return sum(((g.diff(dim=d)) ** 2).mean() for d in (1, 2, 3))


def part_loss(out, t, allow):
    """Where Sapiens labels a body part (or clothing, hair), the rendered discs there must belong
    to a part that can show up as that label: catches limbs carried into the wrong place."""
    P = allow.shape[1]
    alpha = out[1][0][..., 0]
    pr = out[0][0, ..., 3:3 + P] / alpha.clamp(min=1e-3)[..., None]
    seg = t["seg"]
    ok = (alpha.detach() > 0.5) & (t["person"] * t["valid"]).bool() & (seg > 0)
    if ok.sum() < 50:
        return None
    pin = (pr * allow[seg].float()).sum(-1).clamp(max=1)
    return -torch.log(pin[ok] + 0.01).mean()        # softened: keeps pulling even when far off


_LPIPS = {}


def lpips_net(dev):
    """LPIPS with VGG16 features (BSD-2; the ImageNet VGG16 weights come from torchvision's cache)."""
    dev = torch.device(dev).type                       # one copy whether asked for "cuda" or cuda:0
    if dev not in _LPIPS:
        import warnings
        import lpips
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            net = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
        for q in net.parameters():
            q.requires_grad_(False)
        _LPIPS[dev] = net
    return _LPIPS[dev]


def perceptual(pred, gt, t, size=LPIPS_PATCH):
    """LPIPS on a square patch around a random point on the person, at full training resolution:
    rewards matching texture and edges, which per-pixel losses blur away."""
    ys, xs = torch.nonzero((t["person"] * t["valid"]) > 0.5, as_tuple=True)
    if len(ys) < 100:
        return None
    h, w = pred.shape[:2]
    s = min(size, h, w)
    j = int(torch.randint(len(ys), (1,)))
    y0 = min(max(int(ys[j]) - s // 2, 0), h - s)
    x0 = min(max(int(xs[j]) - s // 2, 0), w - s)
    v = t["valid"][y0:y0 + s, x0:x0 + s, None]
    a = (pred[y0:y0 + s, x0:x0 + s] * v).permute(2, 0, 1)[None]
    b = (gt[y0:y0 + s, x0:x0 + s] * v).permute(2, 0, 1)[None]
    return lpips_net(pred.device)(a, b, normalize=True).mean()


def robust_l1(pred, gt, v):
    """L1 over the valid pixels, with pixels far off (ROBUST_C) down-weighted: weights 1 / (1 + (e / c)^2),
    taken as constants (iteratively reweighted). v: (h,w,1) or per channel (h,w,3)."""
    err = (pred - gt).abs()
    w = 1 / (1 + (err.detach().mean(-1, keepdim=True) / ROBUST_C) ** 2)
    v = v.expand_as(err)
    return (err * w * v).sum() / v.sum().clamp(min=1)


def colour_weights(t, v, lit_on):
    """Per-channel weights of the colour loss: with the light model, overexposed channels say nothing about
    colour and nearly unlit ones little (light.channel_weight), on the person; elsewhere just v."""
    if not lit_on:
        return v.expand(*v.shape[:-1], 3)
    p = t["person"][..., None]
    return v * (p * channel_weight(t["img"]) + (1 - p))


def frame_normals(out, t):
    """Per-pixel normals the light falls on: Sapiens' where it has them on the person, the avatar's elsewhere."""
    rn = F.normalize(out[2][0].detach(), dim=-1)
    n, w = (t["lnormal"], t["lnw"]) if "lnormal" in t else (t.get("normal"), t.get("nw"))
    if n is None:
        return rn
    return torch.where((w > 0)[..., None], n, rn)


def patch_normals(tp, t):
    """The frame's Sapiens normals seen through a close-up's pixels (for close-ups without maps of their own)."""
    n = tp["img"].shape[0]
    g = tp["gaff"]
    yy, xx = torch.meshgrid(torch.arange(n, device=g.device, dtype=torch.float32),
                            torch.arange(n, device=g.device, dtype=torch.float32), indexing="ij")
    grid = torch.stack([g[0, 0] * xx + g[0, 1] * yy + g[0, 2], g[1, 0] * xx + g[1, 1] * yy + g[1, 2]], -1)[None]
    nm = F.grid_sample(t["normal"].permute(2, 0, 1)[None], grid, align_corners=True, padding_mode="border")[0]
    nw = F.grid_sample(t["nw"][None, None], grid, mode="nearest", align_corners=True)[0, 0]
    return dict(lnormal=F.normalize(nm.permute(1, 2, 0), dim=-1), lnw=nw)


def lit(rgb, alpha, nrm, sh):
    """Premultiplied linear surface colours under one frame's light sh (3,9) at normals nrm, as premultiplied
    sRGB-encoded values (what the camera recorded)."""
    a = alpha.clamp(min=1e-4)
    return to_srgb(rgb / a * shading(nrm, sh)) * alpha


def daylight(rgb, alpha, tint=None, exposure=1.0):
    """Premultiplied linear surface colours as they'd look in plain daylight (the overall tint taken out, at
    the video's typical brightness), sRGB-encoded."""
    a = alpha.clamp(min=1e-4)
    c = rgb / a * exposure
    if tint is not None:
        c = c / tint_gains(tint).to(c.device)
    return to_srgb(c) * alpha


def fit_light(rgb, alpha, nrm, img, m, ridge=None):
    """One frame's light (3,9) by least squares on pixels m, given the avatar's colours (training frames each
    time they are shown, held-out frames once). The direction-dependent terms are damped (SH_RIDGE) so a light
    can't explain detail that belongs to the surface."""
    ridge = SH_RIDGE if ridge is None else ridge
    a = alpha.clamp(min=1e-4)
    alb, B = (rgb / a)[m], sh_basis(nrm[m])
    obs, w = to_linear(img[m]), channel_weight(img[m])
    damp = torch.tensor([1e-6] + [1.0] * 8, device=rgb.device)
    sh = torch.zeros(3, 9, device=rgb.device)
    for c in range(3):
        A = alb[:, c:c + 1] * B * w[:, c:c + 1]
        AtA, Aty = A.T @ A, A.T @ (obs[:, c] * w[:, c])
        reg = (ridge * AtA.diagonal().mean()).clamp(min=1e-8) * damp
        sh[c] = torch.linalg.solve(AtA + torch.diag(reg), Aty)
    return sh


class RowAdam:
    """Adam for per-frame values (one row per frame) that only touches the row of the frame being shown: rows not
    shown stay where they are, and each row counts its own steps."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, (self.b1, self.b2), self.eps = list(params), lr, betas, eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = [torch.zeros(len(p), dtype=torch.long) for p in self.params]

    @torch.no_grad()
    def step(self, i):
        for p, m, v, t in zip(self.params, self.m, self.v, self.t):
            if p.grad is None:
                continue
            g = p.grad[i]
            t[i] += 1
            m[i] = self.b1 * m[i] + (1 - self.b1) * g
            v[i] = self.b2 * v[i] + (1 - self.b2) * g * g
            n = int(t[i])
            p[i] -= self.lr * (m[i] / (1 - self.b1 ** n)) / ((v[i] / (1 - self.b2 ** n)).sqrt() + self.eps)

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def state_dict(self):
        return dict(m=[x.cpu() for x in self.m], v=[x.cpu() for x in self.v], t=self.t)

    def load_state_dict(self, d):
        self.m = [x.to(p.device) for x, p in zip(d["m"], self.params)]
        self.v = [x.to(p.device) for x, p in zip(d["v"], self.params)]
        self.t = d["t"]


def frame_step(o, i):
    """One optimizer step for frame i's values, whichever kind of optimizer holds them."""
    o.step(i) if isinstance(o, RowAdam) else o.step()


def losses(out, t, cm, bg, grid=None, robust=False, sh=None):
    rgb, alpha = out[0][0, ..., :3], out[1][0]
    depth = out[0][0, ..., -1:]
    rn = out[2][0]
    sn = out[3] if out[3].dim() == 3 else out[3][0]     # normals from depth (gsplat drops the camera axis)
    if sh is not None:
        rgb = lit(rgb, alpha, frame_normals(out, t), sh)
    pred = apply_color(rgb, alpha, cm)
    if grid is not None:
        pred = apply_grid(grid, pred, alpha)
    pred = pred + (1 - alpha) * bg
    gt = t["img"] * t["person"][..., None] + bg * (1 - t["person"][..., None])
    v = t["valid"][..., None]
    L = {}
    cw = colour_weights(t, v, sh is not None)
    L["l1"] = robust_l1(pred, gt, cw) if robust else ((pred - gt).abs() * cw).sum() / cw.sum().clamp(min=1)
    L["ssim"] = 1 - ssim((pred * v).permute(2, 0, 1)[None], (gt * v).permute(2, 0, 1)[None])
    L["mask"] = ((alpha[..., 0] - t["person"]).abs() * t["valid"]).sum() / t["valid"].sum()
    nw = t["nw"]
    L["normal"] = (nw * (1 - (rn * t["normal"]).sum(-1))).sum() / nw.sum().clamp(min=1)
    a = alpha[..., 0].detach()
    L["ncons"] = (a * (1 - (rn * sn).sum(-1))).sum() / a.sum().clamp(min=1)
    if t["depth"] is not None:
        d = depth[..., 0]                                  # already divided by coverage
        m = t["person"] * t["valid"] * (alpha[..., 0].detach() > 0.5)
        L["depth"] = (m * (d - t["depth"]).abs().clamp(max=0.2)).sum() / m.sum().clamp(min=1)
    return L, pred, gt


def joint_prior_weights(model, dev):
    """Pose prior per body joint: looser the further down the joint tree (hands, feet)."""
    depth = [0] * len(model.parents)
    for j in range(1, len(depth)):
        depth[j] = depth[model.parents[j]] + 1
    return torch.tensor([1 / (1 + POSE_DEPTH_FALLOFF * depth[j]) for j in range(1, 22)], device=dev)


def pose_prior(d_go, d_pose, d_tr, d_ex, wj):
    return POSE_REG * 1e-3 * ((d_pose.pow(2).sum(-1) * wj).sum() + d_go.pow(2).sum() * 4 +
                              d_tr.pow(2).sum() * 100 + d_ex.pow(2).sum() * 0.1)


@torch.no_grad()
def warp_basis(car: Carrier, k=None):
    """Control points for the per-frame warp, spread evenly over the rest-pose body (farthest-point sampling),
    and each vertex's weights on its 4 nearest: (V,K) sparse; and the control points' neighbours (K,6)."""
    k = k or WARP_POINTS
    v = car.v_canon
    sel = [0]
    d = (v - v[0]).norm(dim=1)
    for _ in range(k - 1):
        j = int(d.argmax()); sel.append(j)
        d = torch.minimum(d, (v - v[j]).norm(dim=1))
    c = v[sel]
    dd, ii = torch.cdist(v, c).topk(4, largest=False)
    sig = float(d.max()) * 0.75                         # about the spacing of the control points
    w = torch.exp(-(dd / sig) ** 2 / 2)
    w = w / w.sum(1, keepdim=True)
    rows = torch.arange(len(v), device=v.device).repeat_interleave(4)
    W = torch.sparse_coo_tensor(torch.stack([rows, ii.reshape(-1)]), w.reshape(-1), (len(v), k)).coalesce()
    nb = torch.cdist(c, c).topk(7, largest=False).indices[:, 1:]
    return W, nb


def warped(b, W, off):
    """The body of one frame with its warp: every vertex's transform moved by its share of the control points'
    offsets (camera space)."""
    Tv = b["Tv"].clone()
    Tv[:, :3, 3] = Tv[:, :3, 3] + torch.sparse.mm(W, off)
    return dict(b, Tv=Tv)


def fit_pose(av, car, t, inputs, size, wj, steps, sh=None):
    """A held-out frame's pose, fitted to it with the avatar fixed (like a training frame's pose refinement):
    returns the refined (go, pose, tr, ex)."""
    go, pose, tr, ex, e = inputs
    dev = go.device
    for v in av.params.values():
        v.requires_grad_(False)                        # the avatar stays as trained
    bg = torch.full((3,), 0.5, device=dev)
    with torch.no_grad():
        out = av.render(car, car.body(go, pose, tr, ex, e), t["K"], size, bg)
        rgb, alpha = out[0][0, ..., :3], out[1][0]
        if sh is not None:
            rgb = lit(rgb, alpha, frame_normals(out, t), sh)
        m = (t["person"] * t["valid"]).bool() & (alpha[..., 0] > 0.5)
        if m.sum() < 200:
            return go, pose, tr, ex
        cm0 = torch.linalg.lstsq(torch.cat([rgb[m], alpha[m]], -1), t["img"][m]).solution.T
    d = [torch.zeros_like(x, requires_grad=True) for x in (go, pose, tr, ex)]
    cm = cm0.clone().requires_grad_(True)
    opt = torch.optim.Adam(d + [cm], lr=EVAL_POSE_LR)
    with torch.enable_grad():
        for _ in range(steps):
            out = av.render(car, car.body(go + d[0], pose + d[1], tr + d[2], ex + d[3], e), t["K"], size, bg)
            L, _, _ = losses(out, t, cm, bg, sh=sh)
            loss = (1 - W_SSIM) * L["l1"] + W_SSIM * L["ssim"] + W_MASK * L["mask"] + W_NORMAL * L["normal"] \
                + W_DEPTH * 0.2 * L.get("depth", 0.0) + pose_prior(d[0], d[1], d[2], d[3], wj)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return tuple((x + dx).detach() for x, dx in zip((go, pose, tr, ex), d))


class StepTimer:
    """Wall time of each part of a training step (PROFILE), the GPU waited for at each mark."""

    def __init__(self, on):
        self.on, self.acc, self.t = bool(on), {}, 0.0

    def start(self):
        if self.on:
            torch.cuda.synchronize()
            self.t = time.perf_counter()

    def mark(self, name):
        if self.on:
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.acc[name] = self.acc.get(name, 0.0) + now - self.t
            self.t = now

    def report(self, n):
        out = ", ".join(f"{k} {1000 * v / n:.0f}" for k, v in self.acc.items())
        self.acc = {}
        return out


def save_atomic(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)      # a crash while writing leaves the previous save intact


def train(subject: Path, steps=STEPS, log=print, fresh=False, tag=None, settings=None):
    """Returns the trained avatar, or None if it was paused (its state is then in checkpoint.pt of the run's
    folder and the same call continues it; `fresh` starts over instead). `tag`: a test run, kept in
    avatar/runs/<tag>/; `settings`: constants changed for it (apply_settings)."""
    settings = apply_settings(settings)
    gsplat_env.prepare()
    from gsplat.strategy import DefaultStrategy
    dev = "cuda"
    fit = torch.load(subject / "fit.pt", weights_only=False)
    model = SMPLXLite(smplx_path(fit["gender"]), num_betas=len(fit["betas"]), device=dev)
    data = build_data(subject, fit, model, log)
    align_depth(data, fit, model, log)
    if TRAIN_LIMIT:
        tr = data["train"]
        ok = [k for k in tr if data["frames"][k]["depth_ok"]]       # the point cloud starts from their depth
        data["train"] = [ok[round(j * len(ok) / TRAIN_LIMIT)] for j in range(min(TRAIN_LIMIT, len(ok)))]
        log(f"avatar: training on {len(data['train'])} of {len(tr)} frames")
    betas = torch.as_tensor(np.asarray(fit["betas"], np.float32), device=dev)[None]
    offs = fit.get("offsets"); offs = None if offs is None else torch.as_tensor(offs, device=dev).float()
    car = Carrier(model, betas, offs)
    folder = run_dir(subject, tag)
    ck_path = folder / "checkpoint.pt"
    pauses = {folder / PAUSE_FILE, subject / "avatar" / PAUSE_FILE}
    for f in pauses:
        f.unlink(missing_ok=True)                 # a pause asked of an earlier run
    run = {"fit": hashlib.sha1((subject / "fit.pt").read_bytes()).hexdigest(), "train": list(data["train"]),
           "steps": steps, "settings": settings}
    if settings:
        log(f"avatar: run {tag or '(main)'} with " + ", ".join(f"{k}={v}" for k, v in settings.items()))
    ck = None
    if ck_path.exists() and not fresh:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        if ck["run"] != run:
            log("avatar: the saved training state was made with another fit, frames or step count; starting over")
            ck = None
        else:
            log(f"avatar: continuing the saved training from step {ck['step']}/{steps}")
    if ck is None:
        X, C, N, _ = init_points(data, fit, car, log)
        if FILL:
            X, C, N = surface_fill(X, C, N, car, log)
        av = Avatar(X, C, N, dev)
    else:
        av = Avatar.__new__(Avatar)
        av.params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(dev)) for k, v in ck["params"].items()})
    av.update_nn(car)
    train_keys = data["train"]
    nf = len(train_keys)
    base = {k: body_inputs(fit, k, dev) for k in data["keys"]}
    # per-frame unknowns: colour correction, pose changes
    cms = torch.nn.Parameter(torch.cat([torch.eye(3), torch.zeros(3, 1)], 1).repeat(nf, 1, 1).to(dev))
    d_go = torch.nn.Parameter(torch.zeros(nf, 3, device=dev))
    d_pose = torch.nn.Parameter(torch.zeros(nf, 21, 3, device=dev))
    d_tr = torch.nn.Parameter(torch.zeros(nf, 3, device=dev))
    d_ex = torch.nn.Parameter(torch.zeros(nf, 33, 3, device=dev))
    grids = torch.nn.Parameter(grid_identity(nf, dev))
    shs = sh_neutral(nf, dev)                           # per-frame light (LIGHT): solved, not trained
    sh_seen = torch.zeros(nf, dtype=torch.bool)
    W_warp, warp_nb = warp_basis(car)
    warp = torch.nn.Parameter(torch.zeros(nf, W_warp.shape[1], 3, device=dev))   # per-frame warp (WARP)
    wj = joint_prior_weights(model, dev)
    lr = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 5e-3}
    opts = {k: torch.optim.Adam([av.params[k]], lr=lr[k], eps=1e-15) for k in av.params}
    FrameOpt = (lambda ps, lr: RowAdam(ps, lr)) if FRAME_ROWS else (lambda ps, lr: torch.optim.Adam(ps, lr=lr))
    o_frame = FrameOpt([cms], 1e-3)
    o_grid = FrameOpt([grids], GRID_LR)
    o_pose = FrameOpt([d_go, d_pose, d_tr, d_ex], POSE_LR)
    o_warp = RowAdam([warp], WARP_LR)
    frame_vars = {"cms": cms, "d_go": d_go, "d_pose": d_pose, "d_tr": d_tr, "d_ex": d_ex, "grids": grids, "shs": shs,
                  "sh_seen": sh_seen, "warp": warp}
    frame_opts = {"o_frame": o_frame, "o_grid": o_grid, "o_pose": o_pose, "o_warp": o_warp}
    if ck is not None:
        with torch.no_grad():
            for k, v in frame_vars.items():
                if k in ck:
                    v.copy_(ck[k].to(dev))
        for k, o in opts.items():
            o.load_state_dict(ck["opts"][k])
        for k, o in frame_opts.items():
            if k in ck:
                o.load_state_dict(ck[k])
    size = data["size"]
    patches = build_patches(subject, data, fit, log)
    if CLOSE_MAPS:
        build_patch_maps(subject, data, patches, log)     # before the frames go to the GPU: it loads two models
    tens = {k: frame_tensors(data["frames"][k], dev) for k in train_keys}
    log(f"avatar: {sum(len(patches.get(k, [])) for k in train_keys)} close-ups in training frames")
    fine = finest_pixel(data, patches, base, car, train_keys)
    split = max(SPLIT_MIN, SPLIT_PX * fine)
    log(f"avatar: sharpest pictures show {1000 * fine:.2f} mm of body per pixel; discs over "
        f"{1000 * split:.1f} mm are split when refined")
    strategy = DefaultStrategy(key_for_gradient="gradient_2dgs", refine_start_iter=500,
                               refine_stop_iter=int(steps * 0.6), reset_every=3000, refine_every=100,
                               grow_grad2d=GROW_GRAD, grow_scale3d=split, prune_scale3d=0.05, verbose=False)
    strategy.check_sanity(av.params, opts)
    state = strategy.initialize_state(scene_scale=1.0)
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    start, elapsed = 0, 0.0
    if ck is not None:
        state.update({k: v.to(dev) if torch.is_tensor(v) else v for k, v in ck["strategy"].items()})
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"]); torch.cuda.set_rng_state(ck["cuda_rng"])
        start, elapsed = ck["step"], ck["elapsed"]
        del ck
    t0, acc, cnt = time.time() - elapsed, {}, {}
    tm = StepTimer(PROFILE)
    for step in range(start, steps):
        tm.start()
        if POSE_PASS and step == int(steps * POSE_PASS):
            # each training frame is otherwise refined only on the few steps that show it
            t_pass, moved = time.time(), []
            for j, kj in enumerate(train_keys):
                g0, p0, t0_, x0, e0 = base[kj]
                cur = tuple(x.detach() for x in (g0 + d_go[j], p0 + d_pose[j], t0_ + d_tr[j], x0 + d_ex[j]))
                sh_j = shs[j] if LIGHT and sh_seen[j] else None
                new = fit_pose(av, car, tens[kj], cur + (e0,), size, wj, POSE_PASS_STEPS, sh_j)
                for dv, nv, bv in zip((d_go, d_pose, d_tr, d_ex), new, (g0, p0, t0_, x0)):
                    dv.data[j] = nv - bv
                moved.append(float((new[1] - cur[1]).norm(dim=-1).max()))
            for v in av.params.values():
                v.requires_grad_(True)                     # fit_pose held the avatar fixed
            log(f"pose pass at step {step}: {len(train_keys)} frames, {POSE_PASS_STEPS} steps each, "
                f"{time.time() - t_pass:.0f}s; largest joint change per frame: median {np.median(moved):.3f} rad, "
                f"most {max(moved):.3f}")
        i = int(rng.integers(nf)); key = train_keys[i]
        t = tens[key]
        go, pose, tr, ex, e = base[key]
        b = car.body(go + d_go[i], pose + d_pose[i], tr + d_tr[i], ex + d_ex[i], e)
        pose_on = step >= steps * POSE_FROM
        if WARP and pose_on:
            b = warped(b, W_warp, warp[i])
        bg = torch.rand(3, device=dev)
        tm.mark("body")
        xq = av.place(car, b)
        out = av.render(car, b, t["K"], size, bg, parts=True, xq=xq)
        meta = out[-1]
        strategy.step_pre_backward(av.params, opts, state, step, meta)
        tm.mark("render")
        robust = bool(ROBUST) and step >= steps * ROBUST_FROM
        sh_i = None
        if LIGHT:   # the frame's light, solved for the avatar's current colours
            with torch.no_grad():
                a0 = out[1][0]
                m0 = (t["person"] * t["valid"]).bool() & (a0[..., 0] > 0.5)
                if m0.sum() >= 200:
                    f = fit_light(out[0][0, ..., :3], a0, frame_normals(out, t), t["img"], m0)
                    if torch.isfinite(f).all():
                        shs[i] = SH_BLEND * shs[i] + (1 - SH_BLEND) * f if sh_seen[i] else f
                        sh_seen[i] = True
            sh_i = shs[i]
            tm.mark("light")
        L, pred, gt = losses(out, t, cms[i], bg, grids[i], robust=robust, sh=sh_i)
        tm.mark("losses")
        loss_lp = 0.0
        if step >= steps * LPIPS_FROM:
            lpv = perceptual(pred, gt, t)
            if lpv is not None:
                L["lpips"] = lpv
                loss_lp = W_LPIPS * lpv
            tm.mark("lpips")
        lp = part_loss(out, t, car.allow)
        if lp is not None:
            L["part"] = lp
            loss_part = W_PART * lp
        else:
            loss_part = 0.0
        L["grid_tv"] = grid_tv(grids[i])
        tm.mark("part")
        loss_patch, pmeta = 0.0, None
        if step >= steps * PATCH_FROM and patches.get(key):
            pt = patches[key][int(rng.integers(len(patches[key])))]
            tp = patch_tensors(pt, dev)
            if LIGHT and "normal" not in tp:
                tp.update(patch_normals(tp, t))
            n = tp["img"].shape[0]
            op = av.render(car, b, tp["K"], (n, n), bg, xq=xq)   # the same frame: discs already placed
            pmeta = op[-1]
            strategy.step_pre_backward(av.params, opts, state, step, pmeta)   # close-ups also ask for detail
            Lp, _ = patch_losses(op, tp, cms[i], bg, grids[i], use_lpips=step >= steps * LPIPS_FROM, robust=robust,
                                 sh=sh_i)
            for k_, v_ in Lp.items():
                L["close_" + k_] = v_
            loss_patch = W_PATCH * ((1 - W_SSIM) * Lp["l1"] + W_SSIM * Lp["ssim"] + W_MASK * Lp["mask"]
                                    + W_LPIPS * Lp.get("lpips", 0.0) + W_CLOSE_NORMAL * Lp.get("normal", 0.0))
            tm.mark("close-up")
        loss = (1 - W_SSIM) * L["l1"] + W_SSIM * L["ssim"] + W_MASK * L["mask"] + W_NORMAL * L["normal"] \
            + loss_part + W_GRID_TV * L["grid_tv"] + loss_lp + loss_patch
        if step > steps * 0.2:
            loss = loss + W_NCONS * L["ncons"]
        if "depth" in L:
            loss = loss + W_DEPTH * L["depth"] * (1.0 if step < steps * 0.5 else 0.2)
        eye = torch.cat([torch.eye(3, device=dev), torch.zeros(3, 1, device=dev)], 1)
        loss = loss + COLOR_REG * ((cms[i] - eye) ** 2).sum()
        if pose_on:
            loss = loss + pose_prior(d_go[i], d_pose[i], d_tr[i], d_ex[i], wj)
            if WARP:
                wo = warp[i] / WARP_SCALE
                L["warp"] = (wo ** 2).sum(-1).mean()
                loss = loss + WARP_REG * L["warp"] + WARP_SMOOTH * ((wo[:, None] - wo[warp_nb]) ** 2).sum(-1).mean()
        if not torch.isfinite(loss):
            log(f"step {step}: loss not finite, skipped")
            for o in list(opts.values()) + [o_frame, o_grid, o_pose, o_warp]:
                o.zero_grad(set_to_none=True)
            continue
        tm.mark("other losses")
        loss.backward()
        tm.mark("backward")
        for k, v in L.items():
            acc[k] = acc.get(k, 0.0) + float(v.detach())
            cnt[k] = cnt.get(k, 0) + 1
        tm.mark("log")
        # learning-rate decay for positions (as in 3DGS)
        for g in opts["means"].param_groups:
            g["lr"] = lr["means"] * (0.01 ** (step / steps))
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        if HAND_SURFACE:
            keep_on_hands(av, car)
        if SHELL:
            keep_on_shell(av, car)
        frame_step(o_frame, i); o_frame.zero_grad(set_to_none=True)
        frame_step(o_grid, i); o_grid.zero_grad(set_to_none=True)
        if pose_on:
            frame_step(o_pose, i)
            if WARP:
                o_warp.step(i)
        o_pose.zero_grad(set_to_none=True)
        o_warp.zero_grad(set_to_none=True)
        tm.mark("optimizers")
        n_before = len(av.params["means"])
        if pmeta is not None and step < strategy.refine_stop_iter:
            # gsplat counts one picture per step; add the close-up's image-plane gradients to the same
            # statistics (gsplat 1.5's own bookkeeping, as step_post_backward does for `meta`)
            strategy._update_state(av.params, state, pmeta, packed=False)
        strategy.grow_grad2d = GROW_GRAD if n_before < MAX_DISCS else float("inf")
        if (GROW_HANDS != 1 or GROW_HEAD != 1) and state.get("grad2d") is not None \
                and strategy.refine_start_iter < step < strategy.refine_stop_iter and step % strategy.refine_every == 0 \
                and step % strategy.reset_every >= strategy.pause_refine_after_reset:
            # gsplat compares each disc's mean gradient with one threshold: raise the small parts' gradients
            # instead, just before it looks (it clears them after)
            from .register import PARTS
            order = list(PARTS)
            boost = torch.ones(len(order), device=dev)
            boost[order.index("l_hand")] = boost[order.index("r_hand")] = GROW_HANDS
            boost[order.index("head")] = GROW_HEAD
            state["grad2d"] *= boost[av.part]
        strategy.step_post_backward(av.params, opts, state, step, meta, packed=False)
        if len(av.params["means"]) != n_before or step % 500 == 0:
            av.update_nn(car)
            if HAND_SURFACE:
                keep_on_hands(av, car)
        tm.mark("grow, prune")
        if (step + 1) % 500 == 0:
            log(f"step {step + 1}/{steps}: " + ", ".join(f"{k} {v / cnt[k]:.4f}" for k, v in acc.items()) +
                f", {len(av.params['means'])} discs, {time.time() - t0:.0f}s, "
                f"GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
            if PROFILE:
                log(f"  ms per step: {tm.report(500)}")
            acc, cnt = {}, {}
        paused = any(f.exists() for f in pauses)
        if paused or (step + 1) % CHECKPOINT_EVERY == 0:
            cpu = lambda v: v.detach().cpu() if torch.is_tensor(v) else v
            save_atomic(dict(run=run, step=step + 1, elapsed=time.time() - t0,
                             params={k: cpu(v) for k, v in av.params.items()},
                             opts={k: o.state_dict() for k, o in opts.items()},
                             strategy={k: cpu(v) for k, v in state.items()},
                             rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(),
                             **{k: cpu(v) for k, v in frame_vars.items()},
                             **{k: o.state_dict() for k, o in frame_opts.items()}), ck_path)
            if paused:
                for f in pauses:
                    f.unlink(missing_ok=True)
                log(f"avatar: paused at step {step + 1}/{steps}; the state is saved in {ck_path}, and the same "
                    f"command continues from there")
                return None
    res = dict(params={k: v.detach().cpu() for k, v in av.params.items()}, train=train_keys,
               cms=cms.detach().cpu(), d_go=d_go.detach().cpu(), d_pose=d_pose.detach().cpu(),
               d_tr=d_tr.detach().cpu(), d_ex=d_ex.detach().cpu(), grids=grids.detach().cpu(),
               settings=settings, steps=steps, minutes=(time.time() - t0) / 60)
    if WARP:
        res["warp"] = warp.detach().cpu()
        wm = warp.detach().norm(dim=-1)
        log(f"avatar: per-frame warp, median {1000 * float(wm.median()):.1f} mm, 99th percentile "
            f"{1000 * float(wm.flatten().quantile(0.99)):.1f} mm")
    if LIGHT:
        res.update(sh=shs.detach().cpu(), linear=True)
        log(f"avatar: light solved for {int(sh_seen.sum())} of {nf} training frames")
        res.update(find_tint(av, car, base, res, tens, train_keys, size, log))
    torch.save(res, folder / "avatar.pt")
    ck_path.unlink(missing_ok=True)
    log(f"avatar: saved {folder / 'avatar.pt'} ({len(av.params['means'])} discs)")
    return res


@torch.no_grad()
def find_tint(av, car, base, res, tens, keys, size, log=print):
    """The overall tint of the avatar's colours (scan3d/light.py): the person's average skin colour, and any
    white or grey garment, measured on the colours themselves over a sample of training frames."""
    dev = car.v_canon.device
    lum_w = torch.tensor([0.2126, 0.7152, 0.0722])
    exposure = float(((res["sh"][:, :, 0] * SH_C[0]) @ lum_w).median())     # the video's typical light
    ti = {k: i for i, k in enumerate(res["train"])}
    skin_ids = torch.tensor(TONE_IDS, device=dev)
    samples = {}                                # "skin" or a clothing class -> colour samples
    for key in keys[:: max(1, len(keys) // TINT_FRAMES)]:
        t, i = tens[key], ti[key]
        go, pose, tr, ex, e = base[key]
        b = car.body(go + res["d_go"][i].to(dev), pose + res["d_pose"][i].to(dev), tr + res["d_tr"][i].to(dev),
                     ex + res["d_ex"][i].to(dev), e)
        out = av.render(car, b, t["K"], size, torch.zeros(3, device=dev))
        rgb, alpha = out[0][0, ..., :3], out[1][0]
        m = (t["person"] * t["valid"]).bool() & (alpha[..., 0] > 0.9)
        col = rgb / alpha.clamp(min=1e-4)
        seg = t["seg"]
        samples.setdefault("skin", []).append(col[m & torch.isin(seg, skin_ids)])
        for c in CLOTH_IDS:
            sel = m & (seg == c)
            if sel.sum() >= 20:
                samples.setdefault(c, []).append(col[sel])
    skin = torch.cat(samples.pop("skin"))
    if len(skin) < 200:
        log("overall tint: too little skin seen; colours left as learned")
        return dict(tint=torch.zeros(2), exposure=exposure)
    skin_rgb = skin.mean(0).cpu()
    y_skin = float(skin_rgb @ lum_w)
    cands = []
    for c, v in samples.items():
        v = torch.cat(v)
        if len(v) < 500:
            continue
        med = v.median(0).values.cpu()           # robust to prints, stripes and shadows
        cands.append((float(med @ lum_w) / max(y_skin, 1e-6), CLASSES[c], med))
    cands.sort(key=lambda x: -x[0])
    r = overall_tint(skin_rgb, torch.stack([c[2] for c in cands]) if cands else None,
                     [c[0] for c in cands] if cands else None)
    white = cands[r["white"]][1] if r["white"] is not None else None
    log(f"overall tint: {r['note']}" + (f" ({white})" if white else "") +
        f"; skin-only estimate {r['skin_only'].numpy().round(2)}, final {r['tint'].numpy().round(2)} (ln R/G, ln B/G)")
    for y, name, med in cands:
        log(f"  {name}: colour {med.numpy().round(3)}, {y:.2f}x the skin's brightness, "
            f"log ratios {log_chroma(med).numpy().round(2)}")
    return dict(tint=r["tint"], tint_note=r["note"], tint_white=white, skin_rgb=skin_rgb, exposure=exposure)


# ------------------------------------------------------------------ judging and pictures
def load_avatar(subject: Path, dev="cuda", tag=None):
    fit = torch.load(subject / "fit.pt", weights_only=False)
    model = SMPLXLite(smplx_path(fit["gender"]), num_betas=len(fit["betas"]), device=dev)
    betas = torch.as_tensor(np.asarray(fit["betas"], np.float32), device=dev)[None]
    offs = fit.get("offsets"); offs = None if offs is None else torch.as_tensor(offs, device=dev).float()
    car = Carrier(model, betas, offs)
    res = torch.load(run_dir(subject, tag) / "avatar.pt", weights_only=False)
    av = Avatar.__new__(Avatar)
    av.params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(dev)) for k, v in res["params"].items()})
    av.update_nn(car)
    return fit, model, car, av, res


def norm_img(n):
    return ((n * torch.tensor([1., -1, -1], device=n.device) + 1) / 2).clamp(0, 1)   # camera -> viewing colours


@torch.no_grad()
def evaluate(subject: Path, log=print, n_show=6, only=None, tag=None, quick=False, settings=None):
    """Scores and pictures on the frames the avatar never saw. `only`: judge only held-out frames among
    these keys, e.g. the ones two avatars trained with different splits both kept out. `tag`: a test run
    (avatar/runs/<tag>/); `quick`: skip scoring the training frames; `settings`: scoring settings changed on
    top of the run's own (EVAL_POSE_STEPS, say). Scores also go to summary.json."""
    dev = "cuda"
    fit, model, car, av, res = load_avatar(subject, dev, tag)
    apply_settings(res.get("settings"))
    if settings:
        log("avatar: scoring with " + ", ".join(f"{k}={v}" for k, v in apply_settings(settings).items()))
    folder = run_dir(subject, tag)
    data = torch.load(subject / "avatar" / "data.pt", weights_only=False)
    align_depth(data, fit, model, log)
    size = data["size"]
    rows, stats = [], {"train": [], "test": []}
    hand_ids = torch.tensor([CLASSES.index("Left_Hand"), CLASSES.index("Right_Hand")], device=dev)
    patches = build_patches(subject, data, fit, log)
    build_patch_maps(subject, data, patches, log)       # Sapiens' own normals of every close-up, to judge by
    close = {"hand": [], "face": []}                    # PSNR of held-out close-ups
    close_n = {"hand": [], "face": []}                  # surface error (deg) of held-out close-ups
    tiles = []                                          # (detail gain, real, avatar) of held-out close-ups
    ti = {k: i for i, k in enumerate(res["train"])}
    wj = joint_prior_weights(model, dev)
    fit_s, t_eval = 0.0, time.perf_counter()
    W_warp = warp_basis(car, res["warp"].shape[1])[0] if "warp" in res else None
    # judged on the frames this avatar never saw (whatever split it was trained with)
    data["train"] = [k for k in data["keys"] if k in ti]
    data["test"] = [k for k in data["keys"] if k not in ti and held_out(k) and (only is None or k in only)]
    show = data["test"][:: max(1, len(data["test"]) // n_show)][:n_show]
    for split in ("test",) if quick else ("test", "train"):
        for key in data[split]:
            t = frame_tensors(data["frames"][key], dev)
            go, pose, tr, ex, e = body_inputs(fit, key, dev)
            if key in ti:
                i = ti[key]
                go, pose, tr, ex = (go + res["d_go"][i].to(dev), pose + res["d_pose"][i].to(dev),
                                    tr + res["d_tr"][i].to(dev), ex + res["d_ex"][i].to(dev))
            elif EVAL_POSE_STEPS:
                sh0 = None
                if res.get("linear"):     # the light at the registered pose, kept while the pose is fitted
                    with torch.no_grad():
                        o0 = av.render(car, car.body(go, pose, tr, ex, e), t["K"], size, torch.zeros(3, device=dev))
                        m0 = (t["person"] * t["valid"]).bool() & (o0[1][0][..., 0] > 0.5)
                        sh0 = fit_light(o0[0][0, ..., :3], o0[1][0], frame_normals(o0, t), t["img"], m0) \
                            if m0.sum() >= 200 else None
                t_fit = time.perf_counter()
                go, pose, tr, ex = fit_pose(av, car, t, (go, pose, tr, ex, e), size, wj, EVAL_POSE_STEPS, sh0)
                fit_s += time.perf_counter() - t_fit
            b = car.body(go, pose, tr, ex, e)
            if key in ti and W_warp is not None:
                b = warped(b, W_warp, res["warp"][ti[key]].to(dev))
            bg = torch.zeros(3, device=dev)
            out = av.render(car, b, t["K"], size, bg)
            rgb, alpha = out[0][0, ..., :3], out[1][0]
            m = (t["person"] * t["valid"]).bool() & (alpha[..., 0] > 0.5)
            lin = res.get("linear", False)
            if key in ti:
                cm = res["cms"][ti[key]].to(dev)
                if lin:
                    rgb = lit(rgb, alpha, frame_normals(out, t), res["sh"][ti[key]].to(dev))
                pred = apply_color(rgb, alpha, cm)
                if "grids" in res:
                    pred = apply_grid(res["grids"][ti[key]].to(dev), pred, alpha)
                pred = pred.clamp(0, 1)
            else:   # held out: only its colour correction (12 numbers) is fitted, by least squares
                if lin:     # ... after its light (27 numbers), also fitted by least squares
                    sh_f = fit_light(rgb, alpha, frame_normals(out, t), t["img"], m)
                    rgb = lit(rgb, alpha, frame_normals(out, t), sh_f)
                Xa = torch.cat([rgb[m], alpha[m]], -1)
                cm = torch.linalg.lstsq(Xa, t["img"][m]).solution.T
                pred = apply_color(rgb, alpha, cm).clamp(0, 1)
                for pt in patches.get(key, []):          # same colour correction, full resolution
                    tp = patch_tensors(pt, dev, maps=False)  # the map's mask, whatever the run trained with
                    n = tp["img"].shape[0]
                    op = av.render(car, b, tp["K"], (n, n), bg)
                    prgb = op[0][0, ..., :3]
                    if lin:
                        tp.update(patch_normals(tp, t))
                        prgb = lit(prgb, op[1][0], frame_normals(op, tp), sh_f)
                    pp = apply_color(prgb, op[1][0], cm).clamp(0, 1)
                    pm = (tp["sure"] * tp["person"]).bool() & (op[1][0][..., 0] > 0.5)
                    if pm.sum() >= 40:
                        close["face" if pt["kind"] == "face" else "hand"].append(
                            float(-10 * torch.log10(((pp[pm] - tp["img"][pm]) ** 2).mean())))
                    if "normal" in pt:
                        tn = patch_tensors(pt, dev, maps=True)
                        nm = (tn["nw"] > 0) & (op[1][0][..., 0] > 0.5)
                        if nm.sum() >= 40:
                            ang = torch.acos((op[2][0][nm] * tn["normal"][nm]).sum(-1).clamp(-1, 1))
                            close_n["face" if pt["kind"] == "face" else "hand"].append(
                                float(torch.rad2deg(ang).median()))
                    show_p = torch.where(op[1][0] > 0.05, pp, tp["img"])    # avatar over the real background
                    tile = lambda im: cv2.resize((im * 255).byte().cpu().numpy(), (160, 160), interpolation=cv2.INTER_CUBIC)
                    tiles.append((pt["gain"], pt["kind"], tile(tp["img"]), tile(show_p)))
            mse = ((pred[m] - t["img"][m]) ** 2).mean()
            pm = (t["person"] * t["valid"]).bool()
            ys, xs = torch.nonzero(pm, as_tuple=True)
            lp = float("nan")
            if len(ys) >= 100:
                comp = torch.where(m[..., None], pred, t["img"])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                ref = t["img"][ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                lp = float(lpips_net(dev)(comp.permute(2, 0, 1)[None], ref.permute(2, 0, 1)[None], normalize=True))
            P, a = t["person"].bool() & t["valid"].bool(), (alpha[..., 0] > 0.5) & t["valid"].bool()
            iou = float((P & a).sum() / (P | a).sum().clamp(min=1))
            nm = (t["nw"] > 0) & (alpha[..., 0] > 0.5)
            ang = torch.rad2deg(torch.acos((out[2][0][nm] * t["normal"][nm]).sum(-1).clamp(-1, 1)))
            # hands alone: Sapiens' hand pixels, a little widened (fingers are thin)
            hm = torch.isin(t["seg"], hand_ids).float()
            hm = (F.max_pool2d(hm[None, None], 7, 1, 3)[0, 0] > 0) & t["valid"].bool()
            hpsnr = float("nan")
            if hm.sum() >= 40:
                hpsnr = float(-10 * torch.log10(((pred[hm] - t["img"][hm]) ** 2).mean()))
            stats[split].append((float(-10 * torch.log10(mse)), iou, float(ang.median()) if len(ang) else float("nan"),
                                 hpsnr, lp))
            if key in show:
                img = (t["img"] * 255).byte().cpu().numpy()
                pr = (pred * 255).byte().cpu().numpy()
                rn = (norm_img(out[2][0]) * alpha * 255).byte().cpu().numpy()
                sn = (norm_img(t["normal"]) * t["person"][..., None] * 255).byte().cpu().numpy()
                rows.append(np.concatenate([img, pr, rn, sn], 1))
    summary = dict(tag=tag, steps=res.get("steps"), settings=res.get("settings"), minutes=res.get("minutes"),
                   discs=len(av.params["means"]), eval_pose_steps=EVAL_POSE_STEPS)
    log(f"scoring took {time.perf_counter() - t_eval:.0f}s, of which fitting held-out poses {fit_s:.0f}s")
    for split, s in stats.items():
        if not s:
            continue
        s = np.array(s)
        summary[split] = dict(frames=len(s), psnr=float(np.mean(s[:, 0])), iou=float(np.mean(s[:, 1])),
                              normal_deg=float(np.nanmedian(s[:, 2])), hand_psnr=float(np.nanmean(s[:, 3])),
                              lpips=float(np.nanmean(s[:, 4])))
        log(f"{split} frames ({len(s)}): PSNR on the person {np.mean(s[:, 0]):.1f} dB, outline IoU "
            f"{np.mean(s[:, 1]):.3f}, normal error median {np.nanmedian(s[:, 2]):.0f} deg, "
            f"PSNR on the hands {np.nanmean(s[:, 3]):.1f} dB ({int(np.sum(~np.isnan(s[:, 3])))} frames with hands), "
            f"LPIPS on the person {np.nanmean(s[:, 4]):.3f} (lower is better)")
    for kind, v in close.items():
        if v:
            summary[f"close_{kind}_psnr"] = float(np.mean(v))
            log(f"held-out {kind} close-ups ({len(v)}, full resolution): PSNR {np.mean(v):.1f} dB")
    for kind, v in close_n.items():
        if v:
            summary[f"close_{kind}_normal_deg"] = float(np.mean(v))
            log(f"held-out {kind} close-ups: surface direction off Sapiens' by {np.mean(v):.1f} deg (median per "
                f"close-up, averaged)")
    sh = shell_offsets(av, car)
    summary["shell_off_1cm"] = float((sh > 0.01).float().mean())
    log(f"discs over 1 cm off their neighbourhood's distance from the body: {100 * summary['shell_off_1cm']:.1f}%")
    off = hand_offsets(av, car)
    if len(off):
        summary["hand_discs"] = int(len(off))
        summary["hand_off_1cm"] = float((off > 0.01).float().mean())
        log(f"hand discs: {len(off)}, {100 * summary['hand_off_1cm']:.0f}% of them over 1 cm off the fitted hand")
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    if tiles:   # the held-out close-ups with the most detail beyond the map: real | avatar, 4 pairs per row
        tiles.sort(key=lambda x: -x[0])
        pick = [x for x in tiles if x[1] != "face"][:12] + [x for x in tiles if x[1] == "face"][:4]
        pairs = [np.concatenate([a, b], 1) for _, _, a, b in pick]
        pairs += [np.zeros_like(pairs[0])] * (-len(pairs) % 4)
        sheet = np.concatenate([np.concatenate(pairs[r:r + 4], 1) for r in range(0, len(pairs), 4)], 0)
        cv2.imwrite(str(folder / "closeups.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        log(f"held-out close-ups, full resolution (real | avatar): {folder / 'closeups.jpg'}")
    out = folder / "heldout.jpg"
    cv2.imwrite(str(out), np.concatenate(rows, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    log(f"held-out frames (real | avatar | avatar normals | Sapiens normals): {out}")
    turntable(folder, fit, car, av, log, res=res)
    if res.get("linear"):
        light_strip(folder, res, log)
    return summary


@torch.no_grad()
def turntable(folder: Path, fit, car: Carrier, av: Avatar, log=print, views=8, h=640, w=400, res=None):
    """The avatar in a relaxed pose, seen from all around, colour and surface."""
    dev = car.v_canon.device
    pose = torch.zeros(21, 3, device=dev)
    pose[J["left_shoulder"] - 1, 2] = -1.0
    pose[J["right_shoulder"] - 1, 2] = 1.0
    z3 = torch.zeros(3, device=dev)
    b = car.body(z3, pose, z3, torch.zeros(33, 3, device=dev), None)
    V = b["V"]
    c = (V.max(0).values + V.min(0).values) / 2
    height = float(V[:, 1].max() - V[:, 1].min())
    fpx = h * 1.0
    dist = fpx * height * 1.1 / h
    K = torch.tensor([[fpx, 0, w / 2], [0, fpx, h / 2], [0, 0, 1]], device=dev)
    cols, ncols = [], []
    for a in np.linspace(0, 2 * np.pi, views, endpoint=False):
        cam = c + torch.tensor([dist * math.sin(a), 0, dist * math.cos(a)], device=dev)
        fwd = F.normalize(c - cam, dim=0)
        down = torch.tensor([0., -1, 0], device=dev)
        down = F.normalize(down - (down @ fwd) * fwd, dim=0)
        right = torch.cross(down, fwd, dim=0)
        R = torch.stack([right, down, fwd])
        bb = dict(b)
        bb["Tv"] = b["Tv"].clone()
        bb["Tv"][:, :3, :3] = R @ b["Tv"][:, :3, :3]
        bb["Tv"][:, :3, 3] = (b["Tv"][:, :3, 3] - cam) @ R.T
        bb["R"] = R @ b["R"]
        out = av.render(car, bb, K, (h, w), torch.ones(3, device=dev))
        rgb = out[0][0, ..., :3]
        if res is not None and res.get("linear"):     # the surface's own colour, in daylight
            rgb = daylight(rgb, out[1][0], res.get("tint"), res.get("exposure", 1.0))
        cols.append(((rgb + 1 - out[1][0]).clamp(0, 1) * 255).byte().cpu().numpy())
        n = out[2][0]
        ncols.append((((norm_img(n) * out[1][0]) + (1 - out[1][0])) * 255).clamp(0, 255).byte().cpu().numpy())
    img = np.concatenate([np.concatenate(cols, 1), np.concatenate(ncols, 1)], 0)
    p = folder / "turntable.jpg"
    cv2.imwrite(str(p), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    log(f"turntable (colour, surface): {p}")


def light_strip(folder: Path, res, log=print, tile=12, per_row=40):
    """Each training frame's light colour (the constant part of its light), in video order."""
    order = sorted(range(len(res["train"])), key=lambda i: (res["train"][i].rsplit(":", 1)[0],
                                                             int(res["train"][i].rsplit(":", 1)[1])))
    dc = res["sh"][order][:, :, 0].clamp(min=1e-4)                      # (n,3) linear
    if "tint" in res:
        dc = dc / tint_gains(res["tint"])
    dc = dc / dc.max(-1, keepdim=True).values
    enc = (to_srgb(dc) * 255).byte().numpy()
    n = len(enc); rows = -(-n // per_row)
    img = np.full((rows * tile, per_row * tile, 3), 255, np.uint8)
    for j, c in enumerate(enc):
        r, q = divmod(j, per_row)
        img[r * tile:(r + 1) * tile - 1, q * tile:(q + 1) * tile - 1] = c
    p = folder / "lights.png"
    cv2.imwrite(str(p), img[..., ::-1])
    log(f"light colour per training frame, in video order (daylight is white): {p}")


def run_avatar(subject: Path, steps=STEPS, log=print, fresh=False, tag=None, settings=None, quick=False):
    """True when finished, False when paused."""
    if train(subject, steps, log, fresh=fresh, tag=tag, settings=settings) is None:
        return False
    evaluate(subject, log, tag=tag, quick=quick)
    return True


SUMMARY_ROWS = [("test.psnr", "held-out PSNR (dB, higher better)"), ("test.iou", "outline IoU"),
                ("test.lpips", "LPIPS (lower better)"), ("test.normal_deg", "surface error (deg, lower better)"),
                ("test.hand_psnr", "hands PSNR (dB)"), ("close_hand_psnr", "hand close-ups PSNR (dB)"),
                ("close_face_psnr", "face close-ups PSNR (dB)"),
                ("close_hand_normal_deg", "hand close-ups surface error (deg)"),
                ("close_face_normal_deg", "face close-ups surface error (deg)"),
                ("hand_off_1cm", "hand discs over 1 cm off the hand"),
                ("shell_off_1cm", "discs over 1 cm off their neighbours"), ("discs", "discs"),
                ("minutes", "training minutes"), ("eval_pose_steps", "held-out poses fitted (steps)")]


def compare_runs(subject: Path, tags, log=print):
    """Scores of test runs side by side, and their turntables and close-ups stacked (one row each) in
    avatar/runs/compare_turntable.jpg and compare_closeups.jpg."""
    runs = subject / "avatar" / "runs"
    sums = {t: json.loads((runs / t / "summary.json").read_text()) for t in tags}
    def get(d, path):
        for k in path.split("."):
            d = d.get(k) if isinstance(d, dict) else None
        return d
    w = max(len(t) for t in tags) + 2
    log(" " * 38 + "".join(t.rjust(max(w, 9)) for t in tags))
    for path, name in SUMMARY_ROWS:
        vals = [get(sums[t], path) for t in tags]
        if all(v is None for v in vals):
            continue
        fmt = lambda v: "-" if v is None else (f"{v:.0%}" if path.endswith("off_1cm") else
                                               f"{v:,}" if isinstance(v, int) else f"{v:.3f}" if abs(v) < 1 else f"{v:.1f}")
        log(name.ljust(38) + "".join(fmt(v).rjust(max(w, 9)) for v in vals))
    for pic in ("turntable", "closeups"):
        rows = []
        for t in tags:
            f = runs / t / f"{pic}.jpg"
            if not f.exists():
                continue
            im = cv2.imread(str(f))
            if pic == "turntable":                        # 8 views x (colour, surface): half size is enough
                im = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
            band = np.full((36, im.shape[1], 3), 255, np.uint8)
            cv2.putText(band, t, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
            rows.append(np.concatenate([band, im], 0))
        if rows:
            wmax = max(r.shape[1] for r in rows)
            rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
            out = runs / f"compare_{pic}.jpg"
            cv2.imwrite(str(out), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
            log(f"{pic}, one run per row: {out}")
    return sums
