"""Fit one SMPL-X body shape to every observation of the subject.

The body shape (betas) is shared by all frames; each frame has its own pose
and position. Losses:

* 2D keypoints   - SMPL-X joints/landmarks project onto MediaPipe's 2D points.
* 3D directions  - bone directions agree with MediaPipe's 3D world landmarks
                   (this resolves depth and front/back ambiguity).
* inside         - the body must lie inside the person's silhouette. Clothes
                   and hair only make the silhouette bigger, so this is an
                   upper bound that never pushes the body outward.
* skin coverage  - visible skin pixels (face, arms, legs...) must be covered
                   by the body. Skin is a lower bound that clothes can't fake.
* clothes slack  - the clothing outline may stand off the body by at most
                   `clothes_slack` metres (default 3 cm; raise it for baggy
                   clothes). A weak lower bound where there is no skin.
* priors         - shape and pose regularisers, optional known height.

So the fit converges to the "naked" body that explains skin exactly and stays
under clothes and hair: the volume between those bounds is left to the prior.

Re-running after adding videos warm-starts from the previous fit.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from .body_model import J, SMPLXLite
from .observe import SEG_BODY_SKIN, SEG_CLOTHES, SEG_FACE_SKIN

# (MediaPipe index, SMPL-X joint name or landmark name, weight)
CORR = [
    (0, "nose", 1.0), (2, "left_eye", 0.5), (5, "right_eye", 0.5),
    (7, "left_ear", 0.5), (8, "right_ear", 0.5),
    (11, "left_shoulder", 1.0), (12, "right_shoulder", 1.0),
    (13, "left_elbow", 1.0), (14, "right_elbow", 1.0),
    (15, "left_wrist", 1.0), (16, "right_wrist", 1.0),
    (23, "left_hip", 0.6), (24, "right_hip", 0.6),
    (25, "left_knee", 1.0), (26, "right_knee", 1.0),
    (27, "left_ankle", 1.0), (28, "right_ankle", 1.0),
    (29, "left_heel", 0.7), (30, "right_heel", 0.7),
    (31, "left_toe", 0.7), (32, "right_toe", 0.7),
]
MP_IDX = [c[0] for c in CORR]
CORR_W = torch.tensor([c[2] for c in CORR])
# bones for the 3D direction loss, as pairs of positions in CORR
_pos = {c[1]: k for k, c in enumerate(CORR)}
BONES = [(_pos[a], _pos[b]) for a, b in [
    ("right_shoulder", "left_shoulder"), ("right_hip", "left_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_heel", "left_toe"), ("right_heel", "right_toe"),
    ("left_hip", "left_shoulder"), ("right_hip", "right_shoulder"),
    ("nose", "left_ear"), ("nose", "right_ear"),
]]
DT_RES = 160       # resolution of the outside-distance maps
N_SKIN = 256       # skin pixels sampled per frame
N_CLOTH = 192      # clothing-outline pixels sampled per frame
VERT_STRIDE = 4    # vertex subsampling for silhouette terms


def model_points(model: SMPLXLite, out):
    cols = []
    for _, name, _ in CORR:
        if name in J:
            cols.append(out.joints[:, J[name]])
        else:
            cols.append(out.landmarks[:, model.LANDMARKS.index(name)])
    return torch.stack(cols, 1)  # (B, len(CORR), 3)


def gmof(x2, sigma):
    return sigma ** 2 * x2 / (x2 + sigma ** 2)


# ------------------------------------------------------------------ data
class Observations:
    def __init__(self, subject: Path, focal_mult: float, device):
        keys, kp, world, sq, size, seg, imgs = [], [], [], [], [], [], []
        for f in sorted((subject / "obs").glob("*.npz")):
            d = np.load(f, allow_pickle=True)
            n = len(d["frame"])
            keys += [f"{f.stem}:{int(fr)}" for fr in d["frame"]]
            kp.append(d["kp"]); world.append(d["world"]); sq.append(d["sq"]); seg.append(d["seg"])
            size.append(np.repeat(d["size"][None].astype(np.float32), n, 0))
            imgs += list(d["image"])
        if not keys:
            raise RuntimeError(f"No observations in {subject / 'obs'}; run `add` first.")
        self.keys = keys
        self.images = imgs
        self.seg = None                                # filled below, (N,S,S) uint8
        kp, world, sq = np.concatenate(kp), np.concatenate(world), np.concatenate(sq)
        size, seg = np.concatenate(size), np.concatenate(seg)
        self.seg = seg.reshape(seg.shape[0], seg.shape[1], seg.shape[2])
        self.size = size
        self.n = len(keys)
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        self.kp = t(kp[:, MP_IDX])                     # (N,C,3) px + confidence
        self.world = t(world[:, MP_IDX])               # (N,C,3) metres, camera-aligned
        self.sq = t(sq)                                # (N,4) crop boxes, px
        from .camera import load_camera
        cam = load_camera(subject)                     # per-frame zoom, if estimated
        self.focal = t([cam.get(k, focal_mult * s.max()) for k, s in zip(keys, size)])  # (N,)
        self.per_frame_focal = bool(cam)
        self.center = t(size / 2)                      # (N,2)
        dts, skins, cloths = [], [], []
        rng = np.random.default_rng(0)
        for i in range(self.n):
            dt, sk, cl = self._prep_masks(seg[i], sq[i], size[i], rng)
            dts.append(dt); skins.append(sk); cloths.append(cl)
        self.dt = t(np.stack(dts))[:, None]            # (N,1,R,R), crop units
        self.skin, self.skin_mask = (t(x) for x in self._pad(skins, N_SKIN))
        self.cloth, self.cloth_mask = (t(x) for x in self._pad(cloths, N_CLOTH))

    def _pad(self, pts, n):
        pad = np.zeros((self.n, n, 2), np.float32)
        mask = np.zeros((self.n, n), np.float32)
        for i, p in enumerate(pts):
            pad[i, :len(p)] = p
            mask[i, :len(p)] = 1
        return pad, mask

    @staticmethod
    def _prep_masks(seg, sq, size, rng):
        seg = seg.reshape(seg.shape[:2])  # MediaPipe masks may carry a channel axis
        S = seg.shape[0]
        person = (seg > 0).astype(np.uint8)
        # pixels of the crop that fall outside the video frame are "unknown"
        scale = (sq[2] - sq[0]) / S
        xs = sq[0] + (np.arange(S) + 0.5) * scale
        ys = sq[1] + (np.arange(S) + 0.5) * scale
        in_frame = ((ys[:, None] >= 0) & (ys[:, None] < size[1]) &
                    (xs[None] >= 0) & (xs[None] < size[0]))
        if person.any():
            dt = cv2.distanceTransform((1 - person).astype(np.uint8), cv2.DIST_L2, 5) / S
        else:   # no person pixels (failed segmentation): no silhouette constraint, not an infinite one
            dt = np.zeros(person.shape, np.float32)
        dt[~in_frame] = 0
        dt = cv2.resize(dt, (DT_RES, DT_RES), interpolation=cv2.INTER_AREA)
        def sample(mask, n):
            ys_, xs_ = np.nonzero(mask)
            if len(xs_) > n:
                sel = rng.choice(len(xs_), n, replace=False)
                xs_, ys_ = xs_[sel], ys_[sel]
            return np.stack([(xs_ + 0.5) / S, (ys_ + 0.5) / S], 1).astype(np.float32)

        k = np.ones((5, 5), np.uint8)
        skin = cv2.erode(np.isin(seg, [SEG_BODY_SKIN, SEG_FACE_SKIN]).astype(np.uint8), k)
        # clothing pixels on the outline of the person (where a body edge must be near)
        edge = person - cv2.erode(person, np.ones((3, 3), np.uint8))
        cloth_edge = (edge > 0) & (seg == SEG_CLOTHES) & in_frame
        return dt.astype(np.float32), sample(skin, N_SKIN), sample(cloth_edge, N_CLOTH)


# ------------------------------------------------------------------ fitter
def load_hmr(subject: Path, obs: "Observations", log=print):
    """Multi-HMR per-frame results converted to the fit's camera, plus a pooled shape.

    Multi-HMR saw a square crop with its own focal length. The body keeps its 3-D
    pose; depth is scaled by the focal ratio, and the whole body is rotated so the
    ray to the pelvis points where the pelvis appears in the full frame.
    Returns ({key: (go, pose63, pelvis_xyz, extra33x3)}, betas10) or (None, None).
    extra is jaw, eyes (zero) and both hands, in SMPL-X joint order.
    """
    f = subject / "hmr.npz"
    if not f.exists():
        return None, None
    from scipy.spatial.transform import Rotation as Rot
    H = np.load(f)
    size, fh = float(H["size"]), float(H["focal"])
    idx = {k: i for i, k in enumerate(obs.keys)}
    out = {}
    for j, key in enumerate(H["keys"]):
        if key not in idx:
            continue
        i = idx[key]
        sq = H["sq"][j]
        s_ = size / (sq[2] - sq[0])                      # crop px per frame px
        p_h = H["transl"][j].astype(np.float64)          # pelvis, crop camera (m)
        uv_c = p_h[:2] / p_h[2] * fh + size / 2          # pelvis in crop px
        uv_f = sq[:2] + uv_c / s_                        # ... in frame px
        F = float(obs.focal[i]); c = obs.center[i].cpu().numpy()
        ray = np.array([(uv_f[0] - c[0]) / F, (uv_f[1] - c[1]) / F, 1.0])
        ray /= np.linalg.norm(ray)
        dist = np.linalg.norm(p_h) * F / (fh / s_)       # same image size in our camera
        a = p_h / np.linalg.norm(p_h)
        axis = np.cross(a, ray)
        ang = np.arctan2(np.linalg.norm(axis), a @ ray)
        R_fix = Rot.from_rotvec(axis / (np.linalg.norm(axis) + 1e-12) * ang)
        rv = H["rotvec"][j]
        go = (R_fix * Rot.from_rotvec(rv[0])).as_rotvec()
        # Multi-HMR order: 0 global, 1-21 body, 22-36 left hand, 37-51 right hand, 52 jaw
        extra = np.concatenate([rv[52:53], np.zeros((2, 3)), rv[22:37], rv[37:52]])
        out[key] = (go.astype(np.float32), rv[1:22].reshape(-1).astype(np.float32),
                    (ray * dist).astype(np.float32), extra.astype(np.float32))
    w = H["score"][:, None]
    betas = (np.median(H["betas"], 0)).astype(np.float32)
    log(f"Multi-HMR: initial pose for {len(out)} of {obs.n} frames; pooled shape from {len(H['keys'])}")
    return out, betas


class Fitter:
    def __init__(self, model: SMPLXLite, obs: Observations, height_m=None, device="cpu",
                 clothes_slack=0.03):
        self.m, self.o, self.dev = model, obs, device
        self.height_m = height_m
        self.clothes_slack = clothes_slack
        self.vsub = torch.arange(0, model.v_template.shape[0], VERT_STRIDE, device=device)
        self.corr_w = CORR_W.to(device)
        self.extra = torch.zeros(obs.n, 33, 3, device=device)   # jaw/eyes/hands, fixed

    def project(self, X, idx):
        f = self.o.focal[idx][:, None]
        c = self.o.center[idx][:, None]
        z = X[..., 2].clamp(min=0.1)
        return torch.stack([X[..., 0] / z, X[..., 1] / z], -1) * f[..., None] + c

    def to_crop(self, uv, idx):
        sq = self.o.sq[idx]
        return (uv - sq[:, None, :2]) / (sq[:, None, 2:3] - sq[:, None, 0:1])

    def losses(self, betas, go, pose, transl, idx, use_sil=True, w_dir=1.0):
        out = self.m(betas, go, pose.view(-1, 21, 3), transl, self.extra[idx])
        P = model_points(self.m, out)
        uv = self.project(P, idx)
        kp = self.o.kp[idx]
        crop_w = (self.o.sq[idx, 2] - self.o.sq[idx, 0])[:, None]
        err2 = ((uv - kp[..., :2]) ** 2).sum(-1) / crop_w ** 2
        conf = kp[..., 2] * self.corr_w
        L = {"kp": (conf * gmof(err2, 0.03)).sum(1).mean() * 100}

        a, b = zip(*BONES)
        d_m = P[:, list(b)] - P[:, list(a)]
        d_w = self.o.world[idx][:, list(b)] - self.o.world[idx][:, list(a)]
        cos = torch.nn.functional.cosine_similarity(d_m, d_w, dim=-1)
        bconf = torch.minimum(kp[:, list(a), 2], kp[:, list(b), 2])
        L["dir"] = w_dir * (bconf * (1 - cos)).sum(1).mean()

        if use_sil:
            V = out.vertices[:, self.vsub]
            vc = self.to_crop(self.project(V, idx), idx)                 # (B,V,2) in [0,1]
            grid = (vc * 2 - 1)[:, :, None]                              # (B,V,1,2)
            d_out = torch.nn.functional.grid_sample(
                self.o.dt[idx], grid, align_corners=False, padding_mode="zeros")[:, 0, :, 0]
            L["inside"] = (d_out ** 2).sum(1).mean() * 50
            sk, sm = self.o.skin[idx], self.o.skin_mask[idx]
            dmin = torch.cdist(sk, vc).min(-1).values                    # (B,N_SKIN)
            L["skin"] = ((torch.relu(dmin - 0.012) ** 2 * sm).sum(1) /
                         sm.sum(1).clamp(min=1)).mean() * 2000
            # crop units per metre at the body's depth
            crop_w1 = (self.o.sq[idx, 2] - self.o.sq[idx, 0])
            per_m = self.o.focal[idx] / transl[:, 2].clamp(min=0.3).detach() / crop_w1
            slack = (self.clothes_slack * per_m + 0.012)[:, None]
            cl, cm = self.o.cloth[idx], self.o.cloth_mask[idx]
            dcl = torch.cdist(cl, vc).min(-1).values
            L["cloth"] = ((torch.relu(dcl - slack) ** 2 * cm).sum(1) /
                          cm.sum(1).clamp(min=1)).mean() * 500

        pose3 = pose.view(-1, 21, 3)
        L["pose"] = 2e-3 * (pose3 ** 2).sum((1, 2)).mean()
        knees = pose3[:, [J["left_knee"] - 1, J["right_knee"] - 1], 0]
        L["knee"] = (torch.relu(-knees) ** 2).sum(1).mean() * 10
        L["shape"] = 2e-3 * (betas ** 2).sum()
        if getattr(self, "beta_prior", None) is not None:
            k = self.beta_prior.shape[-1]
            L["shape"] = L["shape"] + self.beta_prior_w * ((betas[:, :k] - self.beta_prior) ** 2).sum()
        if self.height_m:
            # a measured height is near-hard: 1 cm off costs about as much as the silhouette terms
            L["height"] = 5000 * (self.m.height(betas) - self.height_m).pow(2).sum()
        return L, uv

    # ------------------------------------------------------------- stages
    def init_frames(self, idx):
        """Analytic global orientation and translation from MediaPipe."""
        o = self.o
        w = o.world[idx]
        pl, pr = _pos["left_hip"], _pos["right_hip"]
        sl, sr = _pos["left_shoulder"], _pos["right_shoulder"]
        x = (w[:, pl] - w[:, pr]) + (w[:, sl] - w[:, sr])
        up = (w[:, sl] + w[:, sr]) / 2 - (w[:, pl] + w[:, pr]) / 2
        x = torch.nn.functional.normalize(x, dim=-1)
        z = torch.nn.functional.normalize(torch.cross(x, up, dim=-1), dim=-1)
        y = torch.cross(z, x, dim=-1)
        R = torch.stack([x, y, z], -1).cpu().numpy()
        from scipy.spatial.transform import Rotation
        go = torch.as_tensor(Rotation.from_matrix(R).as_rotvec(), dtype=torch.float32, device=self.dev)

        kp = o.kp[idx]
        mid_hip2 = (kp[:, pl, :2] + kp[:, pr, :2]) / 2
        mid_sh2 = (kp[:, sl, :2] + kp[:, sr, :2]) / 2
        torso_px = (mid_sh2 - mid_hip2).norm(dim=-1).clamp(min=5)
        torso_m = up.norm(dim=-1).clamp(min=0.2)
        Z = o.focal[idx] * torso_m / torso_px
        XY = (mid_hip2 - o.center[idx]) * Z[:, None] / o.focal[idx][:, None]
        _, j_rest = self.m.shaped(torch.zeros(1, self.m.num_betas, device=self.dev))
        transl = torch.cat([XY, Z[:, None]], 1) - j_rest[0, 0]
        return go, transl

    def fit(self, prev: dict | None, iters=400, log=print, hmr=None, hmr_betas=None):
        o, dev = self.o, self.dev
        N = o.n
        nb = self.m.num_betas
        betas = torch.zeros(1, nb, device=dev)
        go = torch.zeros(N, 3, device=dev)
        pose = torch.zeros(N, 63, device=dev)
        transl = torch.zeros(N, 3, device=dev)
        fresh = np.ones(N, bool)
        if prev:
            betas[0, :len(prev["betas"])] = torch.as_tensor(prev["betas"][:nb], device=dev)
            for i, k in enumerate(o.keys):
                if k in prev["frames"]:
                    g, p, t = prev["frames"][k]
                    go[i], pose[i], transl[i] = (torch.as_tensor(v, device=dev) for v in (g, p, t))
                    fresh[i] = False
        if hmr_betas is not None:
            self.beta_prior = torch.as_tensor(hmr_betas, device=dev)[None]
            self.beta_prior_w = 0.05
            if prev is None:
                betas[0, :len(hmr_betas)] = self.beta_prior[0]
        new = np.nonzero(fresh)[0]
        log(f"fitting {N} frames ({len(new)} new) with {nb} shape parameters")

        # stage 1: pose of new frames, shape fixed
        for s in range(0, len(new), 64):
            idx = torch.as_tensor(new[s:s + 64], device=dev)
            g0, t0 = self.init_frames(idx)
            p0 = torch.zeros(len(idx), 63, device=dev)
            from_hmr = torch.zeros(len(idx), dtype=torch.bool, device=dev)
            if hmr:
                _, j_rest = self.m.shaped(betas)
                for r, i in enumerate(idx.tolist()):
                    h = hmr.get(o.keys[i])
                    if h is not None:
                        g0[r], p0[r] = (torch.as_tensor(x, device=dev) for x in h[:2])
                        t0[r] = torch.as_tensor(h[2], device=dev) - j_rest[0, 0]
                        from_hmr[r] = True
            g = g0.clone().requires_grad_(True)
            t = t0.clone().requires_grad_(True)
            p = p0.clone().requires_grad_(True)
            # analytic starts need a pose-free warm-up; learned starts don't
            warm = 0 if bool(from_hmr.all()) else 80
            opt = torch.optim.Adam([g, t] if warm else [g, t, p], lr=0.02 if warm else 0.005)
            for it in range(250):
                if warm and it == warm:
                    opt = torch.optim.Adam([g, t, p], lr=0.02)
                L, _ = self.losses(betas, g, p, t, idx, use_sil=False, w_dir=2.0)
                loss = L["kp"] + L["dir"] + L["pose"] + L["knee"]
                opt.zero_grad(); loss.backward(); opt.step()
            go[idx], pose[idx], transl[idx] = g.detach(), p.detach(), t.detach()

        # frame weights: drop frames whose keypoint fit is far worse than typical
        resid = self.residuals(betas, go, pose, transl)
        good = resid < max(3 * np.median(resid), 0.02)
        log(f"stage 1 done: median keypoint error {np.median(resid) * 100:.1f}% of crop, "
            f"{(~good).sum()} outlier frames ignored")
        use = torch.as_tensor(np.nonzero(good)[0], device=dev)

        # stage 2: joint shape + pose, with silhouettes
        betas = betas.clone().requires_grad_(True)
        P = [go.clone().requires_grad_(True), pose.clone().requires_grad_(True),
             transl.clone().requires_grad_(True)]
        opt = torch.optim.Adam([{"params": [betas], "lr": 0.03}, {"params": P, "lr": 0.01}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        chunk = 48
        for it in range(iters):
            opt.zero_grad()
            tot = {}
            for s in range(0, len(use), chunk):
                idx = use[s:s + chunk]
                L, _ = self.losses(betas, P[0][idx], P[1][idx], P[2][idx], idx, w_dir=0.5)
                frac = len(idx) / len(use)
                frame_terms = sum(v for k, v in L.items() if k not in ("shape", "height"))
                loss = frame_terms * frac
                if s == 0:
                    loss = loss + L["shape"] + L.get("height", 0)
                loss.backward()
                for k, v in L.items():
                    tot[k] = tot.get(k, 0) + float(v) * (frac if k not in ("shape", "height") else 1)
            opt.step(); sched.step()
            if it % 50 == 0 or it == iters - 1:
                h = float(self.m.height(betas.detach())[0].item())
                log(f"  iter {it:4d}  " + "  ".join(f"{k}={v:.4f}" for k, v in tot.items()) +
                    f"  height={h * 100:.1f}cm")
        betas = betas.detach()
        go, pose, transl = (x.detach() for x in P)
        resid = self.residuals(betas, go, pose, transl)
        frames = {k: (go[i].cpu().numpy(), pose[i].cpu().numpy(), transl[i].cpu().numpy())
                  for i, k in enumerate(o.keys)}
        extra = {k: self.extra[i].cpu().numpy() for i, k in enumerate(o.keys)}
        return {"betas": betas[0].cpu().numpy(), "frames": frames, "extra": extra, "residual": resid,
                "used": good, "height_m": float(self.m.height(betas)[0])}

    @torch.no_grad()
    def residuals(self, betas, go, pose, transl):
        out = []
        for s in range(0, self.o.n, 64):
            idx = torch.arange(s, min(s + 64, self.o.n), device=self.dev)
            _, uv = self.losses(betas, go[idx], pose[idx], transl[idx], idx, use_sil=False)
            kp = self.o.kp[idx]
            cw = (self.o.sq[idx, 2] - self.o.sq[idx, 0])[:, None]
            e = ((uv - kp[..., :2]).norm(dim=-1) / cw)
            c = (kp[..., 2] > 0.5).float()
            out.append(((e * c).sum(1) / c.sum(1).clamp(min=1)).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def preview(self, res, path: Path, n=12):
        """Contact sheet: body vertices projected over the crops."""
        o = self.o
        ids = np.linspace(0, o.n - 1, min(n, o.n)).astype(int)
        betas = torch.as_tensor(res["betas"], device=self.dev)[None]
        tiles = []
        for i in ids:
            g, p, t = (torch.as_tensor(v, device=self.dev)[None] for v in res["frames"][o.keys[i]])
            idx = torch.tensor([i], device=self.dev)
            out = self.m(betas, g, p.view(1, 21, 3), t, self.extra[idx])
            vc = self.to_crop(self.project(out.vertices[:, self.vsub], idx), idx)[0].cpu().numpy()
            img = cv2.imdecode(np.frombuffer(o.images[i], np.uint8), cv2.IMREAD_COLOR)
            S = img.shape[0]
            over = img.copy()
            for x, y in (vc * S).astype(int):
                if 0 <= x < S and 0 <= y < S:
                    cv2.circle(over, (x, y), 1, (80, 220, 255), -1)
            img = cv2.addWeighted(img, 0.45, over, 0.55, 0)
            kp = o.kp[i].cpu().numpy()
            sq = o.sq[i].cpu().numpy()
            for x, y, c in kp:
                if c > 0.5:
                    cv2.circle(img, (int((x - sq[0]) / (sq[2] - sq[0]) * S),
                                     int((y - sq[1]) / (sq[2] - sq[0]) * S)), 3, (0, 0, 255), -1)
            tiles.append(cv2.resize(img, (256, 256)))
        cols = 4
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
        cv2.imwrite(str(path), sheet)


def run_fit(subject: Path, gender="neutral", height_cm=None, focal_mult=0.9, iters=400,
            num_betas=16, clothes_slack_cm=3.0, detail_iters=0, log=print):
    from .paths import smplx_path
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SMPLXLite(smplx_path(gender), num_betas=num_betas, device=dev)
    obs = Observations(subject, focal_mult, dev)
    fit_file = subject / "fit.pt"
    prev = torch.load(fit_file, weights_only=False) if fit_file.exists() else None
    if prev and prev.get("gender") != gender:
        prev = None
    if prev:
        # poses fitted with another focal length sit at the wrong depth: start over
        old = prev.get("focal") or {}
        for k, f_new in zip(obs.keys, obs.focal.cpu().numpy()):
            f_old = old.get(k, prev.get("focal_mult", 0.9) * float(obs.size[obs.keys.index(k)].max()))
            if abs(f_old / f_new - 1) > 0.01:
                log("fit: focal lengths changed since the last fit; fitting from scratch")
                prev = None
                break
    fitter = Fitter(model, obs, height_cm / 100 if height_cm else None, dev,
                    clothes_slack=clothes_slack_cm / 100)
    hmr, hmr_betas = load_hmr(subject, obs, log)
    if hmr_betas is not None:
        neutral = SMPLXLite(smplx_path("neutral"), num_betas=len(hmr_betas), device=dev)
        hmr_betas = model.convert_betas(hmr_betas, neutral)
        for i, k in enumerate(obs.keys):
            if k in hmr:
                fitter.extra[i] = torch.as_tensor(hmr[k][3], device=dev)
    res = fitter.fit(prev, iters=iters, log=log, hmr=hmr, hmr_betas=hmr_betas)
    if detail_iters:
        from .detail import refine_detail
        res["offsets"] = refine_detail(fitter, res, detail_iters, log)
    res["gender"] = gender
    res["focal_mult"] = focal_mult
    res["focal"] = {k: float(f) for k, f in zip(obs.keys, obs.focal.cpu().numpy())}
    torch.save(res, fit_file)
    fitter.preview(res, subject / "fit_preview.jpg")
    summary = {"frames": obs.n, "frames_used": int(res["used"].sum()),
               "height_cm": round(res["height_m"] * 100, 1),
               "height_given": height_cm, "gender_model": gender,
               "median_kp_error_pct": round(float(np.median(res["residual"])) * 100, 2)}
    (subject / "fit_summary.json").write_text(json.dumps(summary, indent=2))
    log(json.dumps(summary, indent=2))
    return res
