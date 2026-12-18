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

Every HOLDOUT-th frame is held out and only used to judge the result.
Writes subjects/<name>/avatar/: data.pt (prepared frames), avatar.pt, renders.
"""
from __future__ import annotations

import json
import math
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

HOLDOUT = 5            # every 5th usable frame is kept out of training
KNN = 4                # body vertices that carry each disc
VOXEL = 0.008          # m, point cloud merge grid
MAX_BODY_DIST = 0.25   # m, depth points further than this from the body are dropped
MAX_DEPTH_STEP = 0.03  # m between neighbouring pixels: steeper is a depth edge ("flying pixels")
AGREE_CELL, AGREE_MIN = 0.02, 3   # keep rest-pose points that this many frames put in the same 2 cm cell
PTS_PER_FRAME = 40000
DEPTH_SPREAD_MAX = 0.025   # m, frames whose depth doesn't agree with the body this well aren't used for depth
STEPS = 15000
POSE_FROM = 0.4        # fraction of training after which poses are refined too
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
    if out.exists():
        data = torch.load(out, weights_only=False)
        if data["keys"] == keys:
            return data
        log("avatar: the registered frames changed, rebuilding the frame data")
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
    frames = {}
    t0 = time.time()
    for f in sorted((subject / "obs").glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        video = json.loads(f.with_suffix(".json").read_text())["video"]
        size = [float(x) for x in d["size"]]
        sq = {int(fr): d["sq"][j] for j, fr in enumerate(d["frame"])}
        want = [int(k.rsplit(":", 1)[1]) for k in keys if k.rsplit(":", 1)[0] == f.stem]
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
    test = keys[HOLDOUT - 1::HOLDOUT]
    data = dict(keys=keys, test=test, train=[k for k in keys if k not in test], frames=frames, size=(h, w))
    torch.save(data, out)
    log(f"avatar data: {len(keys)} frames ({len(test)} held out)")
    return data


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
class Carrier:
    """Moves rest-pose points and discs into a frame along with the fitted body."""

    def __init__(self, model: SMPLXLite, betas, offsets):
        self.model, self.betas, self.offsets = model, betas, offsets
        dev = betas.device
        z = torch.zeros(1, 3, device=dev)
        o = model(betas, z, torch.zeros(1, 21, 3, device=dev), z, None, offsets, lbs=True)
        self.v_canon = o.v_unposed[0]                      # rest pose, neutral face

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

    def render(self, car: Carrier, b, K, size, bg, **kw):
        gsplat_env.prepare()
        from gsplat import rasterization_2dgs
        p = self.params
        idx, wts = self.nn
        x, q = car.carry(b, p["means"], p["quats"], idx, wts)
        h, w = size
        return rasterization_2dgs(x, q, torch.exp(p["scales"]), torch.sigmoid(p["opacities"]),
                                  torch.sigmoid(p["colors"])[None], torch.eye(4, device=x.device)[None], K[None],
                                  w, h, render_mode="RGB+ED", **kw)   # black background: composite later

    def update_nn(self, car: Carrier):
        idx, dist = knn(self.params["means"].detach(), car.v_canon)
        self.nn = (idx, knn_weights(dist))


def frame_tensors(fr, dev):
    nrm = F.normalize(fr["normal"].to(dev).float() @ torch.as_tensor(MCAL, device=dev).T, dim=-1)
    seg = fr["seg"].to(dev)
    nw = torch.ones_like(seg, dtype=torch.float32)
    nw[torch.isin(seg, torch.tensor(HAIR_IDS, device=dev))] = HAIR_NORMAL_W
    person = fr["person"].to(dev)
    valid = ~fr["unknown"].to(dev)
    return dict(img=fr["img"].to(dev).float() / 255, person=person.float(), valid=valid.float(),
                normal=nrm, nw=nw * person * valid,
                depth=fr["depth"].to(dev).float() * fr["dscale"] if fr.get("depth_ok") else None,
                K=fr["K"].to(dev))


def apply_color(rgb, alpha, cm):
    """Per-frame colour correction on a premultiplied render."""
    return rgb @ cm[:, :3].T + alpha * cm[:, 3]


def losses(out, t, cm, bg):
    rgb, alpha = out[0][0, ..., :3], out[1][0]
    depth = out[0][0, ..., 3:4]
    rn = out[2][0]
    sn = out[3] if out[3].dim() == 3 else out[3][0]     # normals from depth (gsplat drops the camera axis)
    pred = apply_color(rgb, alpha, cm) + (1 - alpha) * bg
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
    lr = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 5e-3}
    opts = {k: torch.optim.Adam([av.params[k]], lr=lr[k], eps=1e-15) for k in av.params}
    o_frame = torch.optim.Adam([cms], lr=1e-3)
    o_pose = torch.optim.Adam([d_go, d_pose, d_tr, d_ex], lr=3e-4)
    strategy = DefaultStrategy(key_for_gradient="gradient_2dgs", refine_start_iter=500,
                               refine_stop_iter=int(steps * 0.6), reset_every=3000, refine_every=100,
                               prune_scale3d=0.05, verbose=False)
    strategy.check_sanity(av.params, opts)
    state = strategy.initialize_state(scene_scale=1.0)
    size = data["size"]
    tens = {k: frame_tensors(data["frames"][k], dev) for k in train_keys}
    rng = np.random.default_rng(0)
    t0, acc = time.time(), {}
    for step in range(steps):
        i = int(rng.integers(nf)); key = train_keys[i]
        t = tens[key]
        go, pose, tr, ex, e = base[key]
        b = car.body(go + d_go[i], pose + d_pose[i], tr + d_tr[i], ex + d_ex[i], e)
        bg = torch.rand(3, device=dev)
        out = av.render(car, b, t["K"], size, bg)
        meta = out[-1]
        strategy.step_pre_backward(av.params, opts, state, step, meta)
        L, _, _ = losses(out, t, cms[i], bg)
        loss = (1 - W_SSIM) * L["l1"] + W_SSIM * L["ssim"] + W_MASK * L["mask"] + W_NORMAL * L["normal"]
        if step > steps * 0.2:
            loss = loss + W_NCONS * L["ncons"]
        if "depth" in L:
            loss = loss + W_DEPTH * L["depth"] * (1.0 if step < steps * 0.5 else 0.2)
        eye = torch.cat([torch.eye(3, device=dev), torch.zeros(3, 1, device=dev)], 1)
        loss = loss + COLOR_REG * ((cms[i] - eye) ** 2).sum()
        pose_on = step >= steps * POSE_FROM
        if pose_on:
            loss = loss + POSE_REG * 1e-3 * (d_pose[i].pow(2).sum() + d_go[i].pow(2).sum() * 4 +
                                             d_tr[i].pow(2).sum() * 100 + d_ex[i].pow(2).sum() * 0.1)
        if not torch.isfinite(loss):
            log(f"step {step}: loss not finite, skipped")
            for o in list(opts.values()) + [o_frame, o_pose]:
                o.zero_grad(set_to_none=True)
            continue
        loss.backward()
        for k, v in L.items():
            acc[k] = acc.get(k, 0.0) + float(v.detach())
        # learning-rate decay for positions (as in 3DGS)
        for g in opts["means"].param_groups:
            g["lr"] = lr["means"] * (0.01 ** (step / steps))
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        o_frame.step(); o_frame.zero_grad(set_to_none=True)
        if pose_on:
            o_pose.step()
        o_pose.zero_grad(set_to_none=True)
        n_before = len(av.params["means"])
        strategy.step_post_backward(av.params, opts, state, step, meta, packed=False)
        if len(av.params["means"]) != n_before or step % 500 == 0:
            av.update_nn(car)
        if (step + 1) % 500 == 0:
            log(f"step {step + 1}/{steps}: " + ", ".join(f"{k} {v / 500:.4f}" for k, v in acc.items()) +
                f", {len(av.params['means'])} discs, {time.time() - t0:.0f}s")
            acc = {}
    res = dict(params={k: v.detach().cpu() for k, v in av.params.items()}, train=train_keys,
               cms=cms.detach().cpu(), d_go=d_go.detach().cpu(), d_pose=d_pose.detach().cpu(),
               d_tr=d_tr.detach().cpu(), d_ex=d_ex.detach().cpu())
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
    ti = {k: i for i, k in enumerate(res["train"])}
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
            else:   # held out: only its colour correction (12 numbers) is fitted, by least squares
                Xa = torch.cat([rgb[m], alpha[m]], -1)
                cm = torch.linalg.lstsq(Xa, t["img"][m]).solution.T
            pred = apply_color(rgb, alpha, cm).clamp(0, 1)
            mse = ((pred[m] - t["img"][m]) ** 2).mean()
            P, a = t["person"].bool() & t["valid"].bool(), (alpha[..., 0] > 0.5) & t["valid"].bool()
            iou = float((P & a).sum() / (P | a).sum().clamp(min=1))
            nm = (t["nw"] > 0) & (alpha[..., 0] > 0.5)
            ang = torch.rad2deg(torch.acos((out[2][0][nm] * t["normal"][nm]).sum(-1).clamp(-1, 1)))
            stats[split].append((float(-10 * torch.log10(mse)), iou, float(ang.median()) if len(ang) else float("nan")))
            if key in show:
                img = (t["img"] * 255).byte().cpu().numpy()
                pr = (pred * 255).byte().cpu().numpy()
                rn = (norm_img(out[2][0]) * alpha * 255).byte().cpu().numpy()
                sn = (norm_img(t["normal"]) * t["person"][..., None] * 255).byte().cpu().numpy()
                rows.append(np.concatenate([img, pr, rn, sn], 1))
    for split, s in stats.items():
        s = np.array(s)
        log(f"{split} frames ({len(s)}): PSNR on the person {np.mean(s[:, 0]):.1f} dB, outline IoU "
            f"{np.mean(s[:, 1]):.3f}, normal error median {np.nanmedian(s[:, 2]):.0f} deg")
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
