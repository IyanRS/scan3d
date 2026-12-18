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

import json
import math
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
from .sapiens import CLASSES, H, HAIR_IDS, STORE, W, crop_affine, load_sapiens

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
COLOR_REG, POSE_REG = 0.01, 1.0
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


def orthonormal(M):
    U, _, Vh = torch.linalg.svd(M)
    d = torch.det(U @ Vh)
    U = torch.cat([U[..., :2], U[..., 2:] * d[..., None, None]], -1)
    return U @ Vh


def knn(points, verts, k=KNN, chunk=8192):
    """Indices (N,k) and distances (N,k) of the k nearest vertices."""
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


def patch_tensors(pt, dev):
    pm = pt["person"].to(dev).float() / 255
    valid = (~pt["unknown"].to(dev)).float()
    sure = ((pm < 0.05) | (pm > 0.95)).float()          # the mask comes from the map: skip its blurred edge
    return dict(img=pt["img"].to(dev).float() / 255, person=(pm > 0.5).float(), valid=valid, sure=valid * sure,
                K=pt["K"].to(dev), gaff=pt["gaff"].to(dev))


def patch_losses(out, t, cm, bg, grid=None, use_lpips=False):
    rgb, alpha = out[0][0, ..., :3], out[1][0]
    pred = apply_color(rgb, alpha, cm)
    if grid is not None:
        pred = apply_grid(grid, pred, alpha, t["gaff"])
    pred = pred + (1 - alpha) * bg
    gt = t["img"] * t["person"][..., None] + bg * (1 - t["person"][..., None])
    v = t["sure"][..., None]
    a_, b_ = (pred * v).permute(2, 0, 1)[None], (gt * v).permute(2, 0, 1)[None]
    L = dict(l1=((pred - gt).abs() * v).sum() / (v.sum() * 3).clamp(min=1), ssim=1 - ssim(a_, b_),
             mask=((alpha[..., 0] - t["person"]).abs() * t["sure"]).sum() / t["sure"].sum().clamp(min=1))
    if use_lpips:
        L["lpips"] = lpips_net(pred.device)(a_, b_, normalize=True).mean()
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


class Carrier:
    """Moves rest-pose points and discs into a frame along with the fitted body."""

    def __init__(self, model: SMPLXLite, betas, offsets):
        self.model, self.betas, self.offsets = model, betas, offsets
        dev = betas.device
        z = torch.zeros(1, 3, device=dev)
        o = model(betas, z, torch.zeros(1, 21, 3, device=dev), z, None, offsets, lbs=True)
        self.v_canon = o.v_unposed[0]                      # rest pose, neutral face
        self.vpart, self.allow = part_tables(model)
        self.vpart, self.allow = self.vpart.to(dev), self.allow.to(dev)

    def body(self, go, pose, tr, ex, expr):
        o = self.model(self.betas, go[None], pose[None], tr[None], ex[None], self.offsets,
                       expr=None if expr is None else expr[None], lbs=True)
        Tv = o.Tv[0]
        # disc orientation follows the nearest vertex's rotation; no gradient through the SVD
        # (its gradient is undefined for rotations, whose singular values are all equal)
        return dict(V=o.vertices[0], Tv=Tv, R=orthonormal(Tv[:, :3, :3].detach()), delta=o.v_unposed[0] - self.v_canon)

    @staticmethod
    def carry(b, means, quats, idx, wts):
        T = torch.einsum("nk,nkij->nij", wts, b["Tv"][idx])
        xr = means + torch.einsum("nk,nkc->nc", wts, b["delta"][idx])
        x = torch.einsum("nij,nj->ni", T[:, :3, :3], xr) + T[:, :3, 3]
        q = None if quats is None else mat_to_quat(b["R"][idx[:, 0]] @ quat_to_mat(quats))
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


# ------------------------------------------------------------------ the avatar
class Avatar:
    def __init__(self, X, C, N, dev):
        n = len(X)
        R = frame_from_normal(N)
        self.params = torch.nn.ParameterDict({
            "means": torch.nn.Parameter(X.clone()),
            "scales": torch.nn.Parameter(torch.full((n, 3), math.log(VOXEL * 0.8), device=dev)),
            "quats": torch.nn.Parameter(mat_to_quat(R)),
            "opacities": torch.nn.Parameter(torch.full((n,), 0.5, device=dev).logit()),
            "colors": torch.nn.Parameter(C.clamp(0.02, 0.98).logit()),
        })

    def render(self, car: Carrier, b, K, size, bg, parts=False, **kw):
        """Colour (channels 0-2), then with parts=True one channel per body part, then depth (last)."""
        gsplat_env.prepare()
        from gsplat import rasterization_2dgs
        p = self.params
        idx, wts = self.nn
        x, q = car.carry(b, p["means"], p["quats"], idx, wts)
        h, w = size
        col = torch.sigmoid(p["colors"])
        if parts:
            col = torch.cat([col, F.one_hot(self.part, car.allow.shape[1]).float()], -1)
        return rasterization_2dgs(x, q, torch.exp(p["scales"]), torch.sigmoid(p["opacities"]),
                                  col[None], torch.eye(4, device=x.device)[None], K[None],
                                  w, h, render_mode="RGB+ED", **kw)   # black background: composite later

    def update_nn(self, car: Carrier):
        idx, dist = knn(self.params["means"].detach(), car.v_canon)
        self.nn = (idx, knn_weights(dist))
        self.part = car.vpart[idx[:, 0]]                    # the nearest vertex's body part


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


def losses(out, t, cm, bg, grid=None):
    rgb, alpha = out[0][0, ..., :3], out[1][0]
    depth = out[0][0, ..., -1:]
    rn = out[2][0]
    sn = out[3] if out[3].dim() == 3 else out[3][0]     # normals from depth (gsplat drops the camera axis)
    pred = apply_color(rgb, alpha, cm)
    if grid is not None:
        pred = apply_grid(grid, pred, alpha)
    pred = pred + (1 - alpha) * bg
    gt = t["img"] * t["person"][..., None] + bg * (1 - t["person"][..., None])
    v = t["valid"][..., None]
    L = {}
    L["l1"] = ((pred - gt).abs() * v).sum() / (v.sum() * 3)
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


def train(subject: Path, steps=STEPS, log=print):
    gsplat_env.prepare()
    from gsplat.strategy import DefaultStrategy
    dev = "cuda"
    fit = torch.load(subject / "fit.pt", weights_only=False)
    model = SMPLXLite(smplx_path(fit["gender"]), num_betas=len(fit["betas"]), device=dev)
    data = build_data(subject, fit, model, log)
    align_depth(data, fit, model, log)
    betas = torch.as_tensor(np.asarray(fit["betas"], np.float32), device=dev)[None]
    offs = fit.get("offsets"); offs = None if offs is None else torch.as_tensor(offs, device=dev).float()
    car = Carrier(model, betas, offs)
    X, C, N, _ = init_points(data, fit, car, log)
    av = Avatar(X, C, N, dev)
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
    # pose prior per body joint: looser the further down the joint tree (hands, feet)
    depth = [0] * len(model.parents)
    for j in range(1, len(depth)):
        depth[j] = depth[model.parents[j]] + 1
    wj = torch.tensor([1 / (1 + POSE_DEPTH_FALLOFF * depth[j]) for j in range(1, 22)], device=dev)
    lr = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 5e-3}
    opts = {k: torch.optim.Adam([av.params[k]], lr=lr[k], eps=1e-15) for k in av.params}
    o_frame = torch.optim.Adam([cms], lr=1e-3)
    o_grid = torch.optim.Adam([grids], lr=GRID_LR)
    o_pose = torch.optim.Adam([d_go, d_pose, d_tr, d_ex], lr=3e-4)
    strategy = DefaultStrategy(key_for_gradient="gradient_2dgs", refine_start_iter=500,
                               refine_stop_iter=int(steps * 0.6), reset_every=3000, refine_every=100,
                               prune_scale3d=0.05, verbose=False)
    strategy.check_sanity(av.params, opts)
    state = strategy.initialize_state(scene_scale=1.0)
    size = data["size"]
    tens = {k: frame_tensors(data["frames"][k], dev) for k in train_keys}
    patches = build_patches(subject, data, fit, log)
    log(f"avatar: {sum(len(patches.get(k, [])) for k in train_keys)} close-ups in training frames")
    rng = np.random.default_rng(0)
    t0, acc, cnt = time.time(), {}, {}
    for step in range(steps):
        i = int(rng.integers(nf)); key = train_keys[i]
        t = tens[key]
        go, pose, tr, ex, e = base[key]
        b = car.body(go + d_go[i], pose + d_pose[i], tr + d_tr[i], ex + d_ex[i], e)
        bg = torch.rand(3, device=dev)
        out = av.render(car, b, t["K"], size, bg, parts=True)
        meta = out[-1]
        strategy.step_pre_backward(av.params, opts, state, step, meta)
        L, pred, gt = losses(out, t, cms[i], bg, grids[i])
        loss_lp = 0.0
        if step >= steps * LPIPS_FROM:
            lpv = perceptual(pred, gt, t)
            if lpv is not None:
                L["lpips"] = lpv
                loss_lp = W_LPIPS * lpv
        lp = part_loss(out, t, car.allow)
        if lp is not None:
            L["part"] = lp
            loss_part = W_PART * lp
        else:
            loss_part = 0.0
        L["grid_tv"] = grid_tv(grids[i])
        loss_patch = 0.0
        if step >= steps * PATCH_FROM and patches.get(key):
            pt = patches[key][int(rng.integers(len(patches[key])))]
            tp = patch_tensors(pt, dev)
            n = tp["img"].shape[0]
            op = av.render(car, b, tp["K"], (n, n), bg)
            Lp, _ = patch_losses(op, tp, cms[i], bg, grids[i], use_lpips=step >= steps * LPIPS_FROM)
            for k_, v_ in Lp.items():
                L["close_" + k_] = v_
            loss_patch = W_PATCH * ((1 - W_SSIM) * Lp["l1"] + W_SSIM * Lp["ssim"] + W_MASK * Lp["mask"]
                                    + W_LPIPS * Lp.get("lpips", 0.0))
        loss = (1 - W_SSIM) * L["l1"] + W_SSIM * L["ssim"] + W_MASK * L["mask"] + W_NORMAL * L["normal"] \
            + loss_part + W_GRID_TV * L["grid_tv"] + loss_lp + loss_patch
        if step > steps * 0.2:
            loss = loss + W_NCONS * L["ncons"]
        if "depth" in L:
            loss = loss + W_DEPTH * L["depth"] * (1.0 if step < steps * 0.5 else 0.2)
        eye = torch.cat([torch.eye(3, device=dev), torch.zeros(3, 1, device=dev)], 1)
        loss = loss + COLOR_REG * ((cms[i] - eye) ** 2).sum()
        pose_on = step >= steps * POSE_FROM
        if pose_on:
            loss = loss + POSE_REG * 1e-3 * ((d_pose[i].pow(2).sum(-1) * wj).sum() + d_go[i].pow(2).sum() * 4 +
                                             d_tr[i].pow(2).sum() * 100 + d_ex[i].pow(2).sum() * 0.1)
        if not torch.isfinite(loss):
            log(f"step {step}: loss not finite, skipped")
            for o in list(opts.values()) + [o_frame, o_grid, o_pose]:
                o.zero_grad(set_to_none=True)
            continue
        loss.backward()
        for k, v in L.items():
            acc[k] = acc.get(k, 0.0) + float(v.detach())
            cnt[k] = cnt.get(k, 0) + 1
        # learning-rate decay for positions (as in 3DGS)
        for g in opts["means"].param_groups:
            g["lr"] = lr["means"] * (0.01 ** (step / steps))
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        o_frame.step(); o_frame.zero_grad(set_to_none=True)
        o_grid.step(); o_grid.zero_grad(set_to_none=True)
        if pose_on:
            o_pose.step()
        o_pose.zero_grad(set_to_none=True)
        n_before = len(av.params["means"])
        strategy.step_post_backward(av.params, opts, state, step, meta, packed=False)
        if len(av.params["means"]) != n_before or step % 500 == 0:
            av.update_nn(car)
        if (step + 1) % 500 == 0:
            log(f"step {step + 1}/{steps}: " + ", ".join(f"{k} {v / cnt[k]:.4f}" for k, v in acc.items()) +
                f", {len(av.params['means'])} discs, {time.time() - t0:.0f}s")
            acc, cnt = {}, {}
    res = dict(params={k: v.detach().cpu() for k, v in av.params.items()}, train=train_keys,
               cms=cms.detach().cpu(), d_go=d_go.detach().cpu(), d_pose=d_pose.detach().cpu(),
               d_tr=d_tr.detach().cpu(), d_ex=d_ex.detach().cpu(), grids=grids.detach().cpu())
    torch.save(res, subject / "avatar" / "avatar.pt")
    log(f"avatar: saved {subject / 'avatar' / 'avatar.pt'} ({len(av.params['means'])} discs)")
    return res


# ------------------------------------------------------------------ judging and pictures
def load_avatar(subject: Path, dev="cuda"):
    fit = torch.load(subject / "fit.pt", weights_only=False)
    model = SMPLXLite(smplx_path(fit["gender"]), num_betas=len(fit["betas"]), device=dev)
    betas = torch.as_tensor(np.asarray(fit["betas"], np.float32), device=dev)[None]
    offs = fit.get("offsets"); offs = None if offs is None else torch.as_tensor(offs, device=dev).float()
    car = Carrier(model, betas, offs)
    res = torch.load(subject / "avatar" / "avatar.pt", weights_only=False)
    av = Avatar.__new__(Avatar)
    av.params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(dev)) for k, v in res["params"].items()})
    av.update_nn(car)
    return fit, model, car, av, res


def norm_img(n):
    return ((n * torch.tensor([1., -1, -1], device=n.device) + 1) / 2).clamp(0, 1)   # camera -> viewing colours


@torch.no_grad()
def evaluate(subject: Path, log=print, n_show=6):
    dev = "cuda"
    fit, model, car, av, res = load_avatar(subject, dev)
    data = torch.load(subject / "avatar" / "data.pt", weights_only=False)
    align_depth(data, fit, model, log)
    size = data["size"]
    rows, stats = [], {"train": [], "test": []}
    hand_ids = torch.tensor([CLASSES.index("Left_Hand"), CLASSES.index("Right_Hand")], device=dev)
    patches = build_patches(subject, data, fit, log)
    close = {"hand": [], "face": []}                    # PSNR of held-out close-ups
    tiles = []                                          # (detail gain, real, avatar) of held-out close-ups
    ti = {k: i for i, k in enumerate(res["train"])}
    # judged on the frames this avatar never saw (whatever split it was trained with)
    data["train"] = [k for k in data["keys"] if k in ti]
    data["test"] = [k for k in data["keys"] if k not in ti]
    show = data["test"][:: max(1, len(data["test"]) // n_show)][:n_show]
    for split in ("test", "train"):
        for key in data[split]:
            t = frame_tensors(data["frames"][key], dev)
            go, pose, tr, ex, e = body_inputs(fit, key, dev)
            if key in ti:
                i = ti[key]
                go, pose, tr, ex = (go + res["d_go"][i].to(dev), pose + res["d_pose"][i].to(dev),
                                    tr + res["d_tr"][i].to(dev), ex + res["d_ex"][i].to(dev))
            b = car.body(go, pose, tr, ex, e)
            bg = torch.zeros(3, device=dev)
            out = av.render(car, b, t["K"], size, bg)
            rgb, alpha = out[0][0, ..., :3], out[1][0]
            m = (t["person"] * t["valid"]).bool() & (alpha[..., 0] > 0.5)
            if key in ti:
                cm = res["cms"][ti[key]].to(dev)
                pred = apply_color(rgb, alpha, cm)
                if "grids" in res:
                    pred = apply_grid(res["grids"][ti[key]].to(dev), pred, alpha)
                pred = pred.clamp(0, 1)
            else:   # held out: only its colour correction (12 numbers) is fitted, by least squares
                Xa = torch.cat([rgb[m], alpha[m]], -1)
                cm = torch.linalg.lstsq(Xa, t["img"][m]).solution.T
                pred = apply_color(rgb, alpha, cm).clamp(0, 1)
                for pt in patches.get(key, []):          # same colour correction, full resolution
                    tp = patch_tensors(pt, dev)
                    n = tp["img"].shape[0]
                    op = av.render(car, b, tp["K"], (n, n), bg)
                    pp = apply_color(op[0][0, ..., :3], op[1][0], cm).clamp(0, 1)
                    pm = (tp["sure"] * tp["person"]).bool() & (op[1][0][..., 0] > 0.5)
                    if pm.sum() >= 40:
                        close["face" if pt["kind"] == "face" else "hand"].append(
                            float(-10 * torch.log10(((pp[pm] - tp["img"][pm]) ** 2).mean())))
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
    for split, s in stats.items():
        s = np.array(s)
        log(f"{split} frames ({len(s)}): PSNR on the person {np.mean(s[:, 0]):.1f} dB, outline IoU "
            f"{np.mean(s[:, 1]):.3f}, normal error median {np.nanmedian(s[:, 2]):.0f} deg, "
            f"PSNR on the hands {np.nanmean(s[:, 3]):.1f} dB ({int(np.sum(~np.isnan(s[:, 3])))} frames with hands), "
            f"LPIPS on the person {np.nanmean(s[:, 4]):.3f} (lower is better)")
    for kind, v in close.items():
        if v:
            log(f"held-out {kind} close-ups ({len(v)}, full resolution): PSNR {np.mean(v):.1f} dB")
    if tiles:   # the held-out close-ups with the most detail beyond the map: real | avatar, 4 pairs per row
        tiles.sort(key=lambda x: -x[0])
        pick = [x for x in tiles if x[1] != "face"][:12] + [x for x in tiles if x[1] == "face"][:4]
        pairs = [np.concatenate([a, b], 1) for _, _, a, b in pick]
        pairs += [np.zeros_like(pairs[0])] * (-len(pairs) % 4)
        sheet = np.concatenate([np.concatenate(pairs[r:r + 4], 1) for r in range(0, len(pairs), 4)], 0)
        cv2.imwrite(str(subject / "avatar" / "closeups.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        log(f"held-out close-ups, full resolution (real | avatar): {subject / 'avatar' / 'closeups.jpg'}")
    out = subject / "avatar" / "heldout.jpg"
    cv2.imwrite(str(out), np.concatenate(rows, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    log(f"held-out frames (real | avatar | avatar normals | Sapiens normals): {out}")
    turntable(subject, fit, car, av, log)


@torch.no_grad()
def turntable(subject: Path, fit, car: Carrier, av: Avatar, log=print, views=8, h=640, w=400):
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
        cols.append(((out[0][0, ..., :3] + 1 - out[1][0]).clamp(0, 1) * 255).byte().cpu().numpy())
        n = out[2][0]
        ncols.append((((norm_img(n) * out[1][0]) + (1 - out[1][0])) * 255).clamp(0, 255).byte().cpu().numpy())
    img = np.concatenate([np.concatenate(cols, 1), np.concatenate(ncols, 1)], 0)
    p = subject / "avatar" / "turntable.jpg"
    cv2.imwrite(str(p), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    log(f"turntable (colour, surface): {p}")


def run_avatar(subject: Path, steps=STEPS, log=print):
    train(subject, steps, log)
    evaluate(subject, log)
