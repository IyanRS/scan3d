"""The head, rebuilt from the close-ups (docs/REDESIGN.md, steps 1 and 2).

The avatar step lined frames up to a few millimetres on the face and averaged them all, which leaves
no detail. Here the head is solved on its own, from the frames that show it best:

  frames     for every sampled frame with a large face, the sharpest frame within a fraction of a
             second of it (same shot), cut out at the video's own resolution
  landmarks  Sapiens' face keypoints again, on a tight head crop: several times more pixels per
             landmark than in the whole-person crop, averaged over shifted and mirrored copies
  solve      one solve over all frames: where each landmark sits on this person's head (free, not a
             shape space), each frame's head pose and zoom, and how the face moves (expressions)
  mesh       the body model's head, moved onto the solved landmarks
  texture    for every point of the head, the detail of the frames that show it best: not the mean

Everything is kept in subjects/<name>/head/.  Run: python -m scan3d.head SUBJECT [STEP ...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .sapiens import CLASSES, H, KP, W

FACE_MIN = 150       # px across the face landmarks in the video: below this a frame adds no detail
WINDOW = 8           # frames either side of a sampled frame that are searched for the sharpest one
CUT = 18.0           # mean change (0-255) between neighbouring frames' thumbnails that counts as a cut
CROP = 3.0           # side of the saved head crop / face width
NORMAL_CROP = 1.6    # x face width: the normal model gives most detail when the face fills its input (0.6: it breaks)
LM_CROP = 2.5        # side of the crop the landmarks are found in / face width
LM_SHIFT = 0.12      # that crop sits this far below the face centre (x its side): neck and shoulders in view
LM_JITTER = 3        # shifted copies of the crop; each is also mirrored
FACE_KP = np.arange(70, 308)     # Sapiens keypoints308: the face
FACE_BOX = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "tip_of_chin", "l_outer_eye", "r_outer_eye")


def head_dir(subject: Path) -> Path:
    d = subject / "head"
    d.mkdir(exist_ok=True)
    return d


def face_box(kp_frame, conf=0.3):
    """Centre and width (frame px) of the face from whole-person keypoints (308,3 in frame px)."""
    q = kp_frame[[KP[n] for n in FACE_BOX]]
    q = q[q[:, 2] > conf, :2]
    if len(q) < 4:
        return None
    lo, hi = q.min(0), q.max(0)
    return (lo + hi) / 2, float((hi - lo).max())


def sharpness(bgr, c, ext):
    """Detail in the inner face, measured at one common size so that zoom doesn't count as sharpness."""
    side = 0.9 * ext
    M = np.float32([[128 / side, 0, 64 - 128 / side * c[0]], [0, 128 / side, 64 - 128 / side * c[1]]])
    g = cv2.cvtColor(cv2.warpAffine(bgr, M, (128, 128), flags=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


# ------------------------------------------------------------------ frames
def told_apart(stems):
    """What to add to the first 20 letters of each video's name where several start alike; nothing where they differ."""
    stems = sorted(stems)
    return {a: f"_{i}" if sum(b[:20] == a[:20] for b in stems) > 1 else "" for i, a in enumerate(stems)}


def pick_frames(subject: Path, log=print):
    """The sharpest frame near every sampled close-up, cut out at full resolution: head/frames.npz + crops."""
    out = head_dir(subject)
    (out / "crops").mkdir(exist_ok=True)
    cands = []
    for f in sorted((subject / "sapiens").glob("*.npz")):
        d = np.load(f)
        video = json.loads((subject / "obs" / (f.stem + ".json")).read_text())["video"]
        A, kp, frames = d["A"], d["kp"], d["frame"]
        for j, fr in enumerate(frames):
            Ai = cv2.invertAffineTransform(A[j].astype(np.float64))
            k = kp[j].copy()
            k[:, :2] = k[:, :2] @ Ai[:, :2].T + Ai[:, 2]                 # stored-map px -> frame px
            fb = face_box(k)
            if fb is not None and fb[1] >= FACE_MIN:
                cands.append(dict(stem=f.stem, video=video, f0=int(fr), c=fb[0], ext=fb[1]))
    log(f"head frames: {len(cands)} sampled frames have a face of {FACE_MIN} px or more")
    tell = told_apart({c["stem"] for c in cands})
    for c in cands:
        c["tell"] = tell[c["stem"]]
    rows, t0 = [], time.time()
    for video in sorted({c["video"] for c in cands}):
        mine = sorted((c for c in cands if c["video"] == video), key=lambda c: c["f0"])
        want = sorted({f for c in mine for f in range(c["f0"] - WINDOW, c["f0"] + WINDOW + 1) if f >= 0})
        cap = cv2.VideoCapture(video)
        i, k, buf, ci = 0, 0, {}, 0
        while k < len(want) and cap.grab():
            if i == want[k]:
                ok, bgr = cap.retrieve()
                if ok:
                    buf[i] = bgr
                k += 1
                while ci < len(mine) and i >= mine[ci]["f0"] + WINDOW:      # this close-up's window is complete
                    rows.append(_best_of_window(mine[ci], buf, out))
                    for old in [f for f in buf if f < (mine[ci + 1]["f0"] - WINDOW if ci + 1 < len(mine) else 1e18)]:
                        del buf[old]
                    ci += 1
                    if ci % 50 == 0:
                        log(f"head frames: {ci} of {len(mine)} close-ups, {time.time() - t0:.0f}s")
            i += 1
        cap.release()
        for c in mine[ci:]:                                                 # the video ended inside a window
            rows.append(_best_of_window(c, buf, out))
    rows = [r for r in rows if r is not None]
    np.savez(out / "frames.npz", **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    gain = np.array([r["sharp"] / max(r["sharp0"], 1e-6) for r in rows])
    log(f"head frames: kept {len(rows)}; the sharpest neighbour is the sampled frame itself in "
        f"{100 * np.mean([r['frame'] == r['f0'] for r in rows]):.0f}%, and x{np.median(gain):.2f} sharper at the median "
        f"(x{np.percentile(gain, 90):.2f} for the top tenth)")
    return rows


def _best_of_window(c, buf, out):
    f0 = c["f0"]
    if f0 not in buf:
        return None
    thumb = lambda f: cv2.cvtColor(cv2.resize(buf[f], (64, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    same = [f0]
    for step in (1, -1):                       # walk out from the sampled frame until a cut
        f, prev = f0 + step, thumb(f0)
        while f in buf and abs(f - f0) <= WINDOW:
            cur = thumb(f)
            if np.abs(cur - prev).mean() > CUT:
                break
            same.append(f)
            prev, f = cur, f + step
    sh = {f: sharpness(buf[f], c["c"], c["ext"]) for f in same}
    best = max(sh, key=sh.get)
    bgr = buf[best]
    side = CROP * c["ext"]
    x0, y0 = int(max(0, round(c["c"][0] - side / 2))), int(max(0, round(c["c"][1] - side / 2 + 0.1 * side)))
    x1, y1 = int(min(bgr.shape[1], x0 + round(side))), int(min(bgr.shape[0], y0 + round(side)))
    name = f"{c['stem'][:20].replace(' ', '_')}{c['tell']}_{best:06d}.png"
    cv2.imwrite(str(out / "crops" / name), bgr[y0:y1, x0:x1])
    return dict(stem=c["stem"], video=c["video"], f0=f0, frame=best, cx=c["c"][0], cy=c["c"][1], ext=c["ext"],
                x0=x0, y0=y0, w=x1 - x0, h=y1 - y0, size_w=bgr.shape[1], size_h=bgr.shape[0],
                sharp=sh[best], sharp0=sh[f0], n_same=len(same), crop=name)


def load_frames(subject: Path):
    z = np.load(head_dir(subject) / "frames.npz", allow_pickle=True)
    return [{k: z[k][i].item() if z[k][i].shape == () else z[k][i] for k in z.files} for i in range(len(z["frame"]))]


# ------------------------------------------------------------------ landmarks
def decode_heatmaps(hm, win=3):
    """Peak of each heatmap, refined to the weighted centre of the values around it.
    hm (K,h,w) -> (K,3): x, y in heatmap px, score. The plain peak only lands on whole heatmap pixels,
    each a quarter of the input's resolution."""
    K_, hh, ww = hm.shape
    sc, idx = hm.view(K_, -1).max(1)
    ys, xs = idx // ww, idx % ww
    off = torch.arange(-win, win + 1, device=hm.device)
    yy = (ys[:, None] + off[None]).clamp(0, hh - 1)
    xx = (xs[:, None] + off[None]).clamp(0, ww - 1)
    patch = hm[torch.arange(K_, device=hm.device)[:, None, None], yy[:, :, None], xx[:, None, :]].clamp(min=0)
    patch = patch - patch.amin((1, 2), keepdim=True)
    wsum = patch.sum((1, 2)).clamp(min=1e-9)
    x = (patch.sum(1) * xx.float()).sum(1) / wsum
    y = (patch.sum(2) * yy.float()).sum(1) / wsum
    return torch.stack([x, y, sc], -1)


def crop_matrix(c, side):
    """2x3 affine, frame px -> the 1024x768 model input: a crop `side` px wide centred on c."""
    k = W / side
    return np.float32([[k, 0, W / 2 - k * c[0]], [0, k, H / 2 - k * c[1]]])


class Landmarker:
    """Sapiens pose on a head crop of a frame: keypoints in frame px."""

    def __init__(self, dev="cuda"):
        from .paths import MODELS
        from .sapiens import _model
        self.dev = dev
        self.m = _model("pose", dev)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        cfg = json.loads((MODELS / "sapiens2" / "pose" / "config.json").read_text())
        self.swap = np.arange(308)                    # the keypoint each one becomes in a mirrored picture
        for a, b in cfg.get("flip_pairs", []):
            self.swap[a], self.swap[b] = b, a

    @torch.no_grad()
    def once(self, bgr, M, mirror=False):
        crop = cv2.warpAffine(bgr, M, (W, H), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
        if mirror:
            crop = crop[:, ::-1]
        x = torch.as_tensor(crop[..., ::-1].copy(), device=self.dev).permute(2, 0, 1)[None].float() / 255
        with torch.autocast(self.dev, dtype=torch.bfloat16, enabled=self.dev == "cuda"):
            hm = self.m(pixel_values=(x - self.mean) / self.std).heatmaps.float()[0]
        k = decode_heatmaps(hm).cpu().numpy()
        hh, ww = hm.shape[1:]
        xi, yi = (k[:, 0] + 0.5) * W / ww - 0.5, (k[:, 1] + 0.5) * H / hh - 0.5     # input px
        if mirror:
            xi = W - 1 - xi
        Mi = cv2.invertAffineTransform(M.astype(np.float64))
        p = np.stack([xi, yi], 1) @ Mi[:, :2].T + Mi[:, 2]
        out = np.concatenate([p, k[:, 2:]], 1).astype(np.float32)
        return out[self.swap] if mirror else out

    def face(self, bgr, c, ext, rng):
        """Keypoints (308,3: frame px, score) averaged over shifted and mirrored crops, and their spread
        (308,) in px: how much the copies disagree, which is the measurement noise of each landmark."""
        side = LM_CROP * ext
        first = self.once(bgr, crop_matrix(c + np.array([0, LM_SHIFT * side]), side))
        fb = face_box(first)
        if fb is not None:                            # centre the crop on the face as found in it
            c, ext = fb
            side = LM_CROP * ext
        runs = []
        for j in range(LM_JITTER):
            jc = c + np.array([0, LM_SHIFT * side]) + (rng.uniform(-0.03, 0.03, 2) * side if j else 0)
            js = side * (rng.uniform(0.95, 1.05) if j else 1.0)
            for mirror in (False, True):
                runs.append(self.once(bgr, crop_matrix(jc, js), mirror))
        R = np.stack(runs)                            # (runs,308,3)
        w = np.clip(R[..., 2:], 1e-3, None)
        mean = (R[..., :2] * w).sum(0) / w.sum(0)
        spread = np.sqrt(((R[..., :2] - mean) ** 2 * w).sum(0).sum(-1) / w.sum(0)[:, 0])
        return np.concatenate([mean, R[..., 2].mean(0)[:, None]], 1).astype(np.float32), spread.astype(np.float32), (c, ext)


def find_landmarks(subject: Path, log=print):
    """Face landmarks of every picked frame, from tight crops: head/landmarks.npz."""
    out = head_dir(subject)
    rows = load_frames(subject)
    lm = Landmarker()
    rng = np.random.default_rng(0)
    kp, noise, box = [], [], []
    t0 = time.time()
    for n, r in enumerate(rows):
        crop = cv2.imread(str(out / "crops" / str(r["crop"])))
        # the crop is a window of the frame: work in a canvas the size of the frame's coordinates around it
        c = np.array([r["cx"] - r["x0"], r["cy"] - r["y0"]], np.float64)
        k, s, (c2, ext2) = lm.face(crop, c, float(r["ext"]), rng)
        k[:, 0] += r["x0"]; k[:, 1] += r["y0"]
        kp.append(k); noise.append(s); box.append([c2[0] + r["x0"], c2[1] + r["y0"], ext2])
        if (n + 1) % 50 == 0:
            log(f"head landmarks: {n + 1} of {len(rows)} frames, {time.time() - t0:.0f}s")
    kp, noise, box = np.stack(kp), np.stack(noise), np.array(box, np.float32)
    np.savez(out / "landmarks.npz", kp=kp, noise=noise, box=box, frame=np.array([r["frame"] for r in rows]))
    good = kp[:, FACE_KP, 2] > 0.5
    mm = 150.0 / box[:, 2:3]                                      # the landmark box is roughly 15 cm
    log(f"head landmarks: {len(rows)} frames; {100 * good.mean():.0f}% of face landmarks found with confidence; "
        f"noise of the averaged landmark: median {np.median((noise[:, FACE_KP] * mm)[good]) / np.sqrt(2 * LM_JITTER):.2f} mm")
    return kp, noise


# ------------------------------------------------------------------ solve
HEAD_JOINTS = (12, 15, 22, 23, 24)                       # neck, head, jaw, eyes
EYE_JOINTS = (23, 24)
SOLVE_KP = np.concatenate([np.arange(0, 5), FACE_KP])    # nose, eyes, ears, then the face
RANK = 12            # ways the face moves (jaw, lips, brows, lids ...) that are learned from the frames
MM_FACE = 150.0      # the landmark box is about this wide: only used to report noise in mm
SIGMA_MIN, SIGMA_MAX = 0.5, 6.0     # mm: bounds on how well a landmark is expected to fit a rigid head
STEADY = 1.0         # mm: landmarks that fit a rigid head this well set the head's pose
HOLD = 5             # one frame in this many is kept out of the shape solve, to test it
NEAR = 0.008         # m: landmarks closer together than this share one vote on the head's pose
FAR = 6.0            # m: the camera distance every frame starts from


def head_setup(subject: Path):
    """The fitted body's head in its rest pose, and what is needed to pose it."""
    from .body_model import SMPLXLite
    from .paths import smplx_path
    fit = torch.load(subject / "fit.pt", weights_only=False)
    model = SMPLXLite(smplx_path(fit["gender"]), num_betas=len(fit["betas"]), device="cpu")
    betas = torch.as_tensor(np.asarray(fit["betas"], np.float32))[None]
    z = torch.zeros(1, 3)
    with torch.no_grad():
        o = model(betas, z, torch.zeros(1, 21, 3), z, None, None, lbs=True)
    rest = o.v_unposed[0].numpy().astype(np.float64)
    wts = model.weights.numpy()
    hw = wts[:, list(HEAD_JOINTS)].sum(1)
    faces = np.asarray(model.faces)
    hf = faces[(hw[faces] > 0.5).all(1)]                 # faces of the head and neck
    rigid = int(np.argmax(wts[:, 15]))                   # a vertex that follows the head joint alone
    return dict(fit=fit, model=model, betas=betas, rest=rest, faces=hf, rigid=rigid, head_w=hw,
                eye_w=wts[:, list(EYE_JOINTS)].sum(1))


def fit_poses(S, rows):
    """The registered head pose of each picked frame (taken from its sampled frame): rotation and
    translation from the rest pose to the camera, the posed vertices, the focal length (frame px)."""
    from .outline import frame_focal
    fit, model = S["fit"], S["model"]
    T = lambda x: torch.as_tensor(np.asarray(x, np.float32))
    R, t, f, V = [], [], [], []
    for r in rows:
        k = f"{r['stem']}:{int(r['f0'])}"
        go, pose, tr = (T(x) for x in fit["frames"][k][:3])
        ex = fit.get("extra", {}).get(k); ex = torch.zeros(33, 3) if ex is None else T(ex)
        e = fit.get("expr", {}).get(k); e = None if e is None else T(e)[None]
        with torch.no_grad():
            o = model(S["betas"], go.view(1, 3), pose.view(1, 21, 3), tr.view(1, 3), ex.view(1, 33, 3), None, expr=e, lbs=True)
        Tv = o.Tv[0, S["rigid"]].numpy().astype(np.float64)
        R.append(Tv[:3, :3]); t.append(Tv[:3, 3]); V.append(o.vertices[0].numpy())
        f.append(frame_focal(fit, k, [float(r["size_w"]), float(r["size_h"])]))
    return np.stack(R), np.stack(t), np.array(f, np.float64), np.stack(V)


def on_head(subject: Path, xy):
    """(N,K) bool: the landmark's pixel is labelled as part of the head, or lies next to one that is, so it
    is not behind a microphone, a hand or anything else. xy (N,K,2) frame px."""
    mk = np.load(head_dir(subject) / "masks.npz")
    seg, M, ids = mk["seg"], mk["M"], mk["head_ids"]
    out = np.ones(xy.shape[:2], bool)
    k = np.ones((9, 9), np.uint8)
    for i in range(len(seg)):
        head = cv2.dilate(np.isin(seg[i], ids).astype(np.uint8), k)
        u = np.rint(M[i, 0, 0] * xy[i, :, 0] + M[i, 0, 1] * xy[i, :, 1] + M[i, 0, 2]).astype(int)
        v = np.rint(M[i, 1, 0] * xy[i, :, 0] + M[i, 1, 1] * xy[i, :, 1] + M[i, 1, 2]).astype(int)
        inside = (u >= 0) & (v >= 0) & (u < head.shape[1]) & (v < head.shape[0])
        out[i, inside] = head[v[inside], u[inside]] > 0
    return out


def lift(S, V, f, cxy, uv, ok):
    """Where each landmark's ray meets the posed head, as a point of the rest pose.
    V (N,nv,3) posed vertices, uv (N,K,2) frame px, ok (N,K). -> rest positions (N,K,3), hit (N,K)."""
    F_ = torch.as_tensor(S["faces"])
    rest = torch.as_tensor(S["rest"])
    N, K_ = uv.shape[:2]
    P, hit = np.zeros((N, K_, 3)), np.zeros((N, K_), bool)
    for i in range(N):
        tri = torch.as_tensor(V[i], dtype=torch.float64)[F_]                         # (T,3,3) camera
        d = torch.as_tensor(np.concatenate([(uv[i] - cxy[i]) / f[i], np.ones((K_, 1))], 1))   # (K,3)
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        pv = torch.cross(d[:, None], e2[None], dim=-1)                               # (K,T,3)
        det = (pv * e1[None]).sum(-1)
        inv = 1.0 / torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
        tv = -tri[:, 0][None]                                                        # ray origin is the camera
        u = (tv * pv).sum(-1) * inv
        qv = torch.cross(tv.expand(K_, -1, -1), e1[None].expand(K_, -1, -1), dim=-1)
        v = (qv * d[:, None]).sum(-1) * inv
        tt = (qv * e2[None]).sum(-1) * inv
        good = (u >= 0) & (v >= 0) & (u + v <= 1) & (tt > 0) & (det.abs() > 1e-12)
        tt = torch.where(good, tt, torch.full_like(tt, 1e9))
        tmin, fi = tt.min(1)
        ar = torch.arange(K_)
        bb = torch.stack([1 - u[ar, fi] - v[ar, fi], u[ar, fi], v[ar, fi]], -1)
        P[i] = (rest[F_[fi]] * bb[..., None]).sum(1).numpy()
        hit[i] = (tmin < 1e8).numpy() & ok[i]
    return P, hit


def pnp_poses(L, seen, kp, conf, f, cxy, R0, t0):
    """A starting head pose per frame from its landmarks and the generic landmark positions L, kept where
    it fits the frame's landmarks better than the registered pose does."""
    R, t, n = R0.copy(), t0.copy(), 0
    for i in range(len(kp)):
        m = conf[i] & seen
        if m.sum() < 20:
            continue
        obj, img = L[m].astype(np.float64), kp[i, m, :2].astype(np.float64)
        Km = np.array([[f[i], 0, cxy[i, 0]], [0, f[i], cxy[i, 1]], [0, 0, 1]], np.float64)

        def err(R_, t_):
            c = obj @ R_.T + t_
            return np.median(np.linalg.norm(c[:, :2] / c[:, 2:] * f[i] + cxy[i] - img, axis=1))
        try:
            ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, Km, None, reprojectionError=max(4.0, 0.02 * np.ptp(img[:, 0])),
                                                 iterationsCount=300, flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            continue
        if not ok or inl is None or len(inl) < 20:
            continue
        rv, tv = cv2.solvePnPRefineLM(obj[inl[:, 0]], img[inl[:, 0]], Km, None, rv, tv)
        Rn, tn = cv2.Rodrigues(rv)[0], tv[:, 0]
        if tn[2] > 0 and err(Rn, tn) < err(R0[i], t0[i]):
            R[i], t[i], n = Rn, tn, n + 1
    return R, t, n


def similarity(A, B, w):
    """The rotation Q, scale s and shift c that take points A onto B (weights w): B ~ s * A @ Q.T + c."""
    w = w / w.sum()
    ma, mb = (A * w[:, None]).sum(0), (B * w[:, None]).sum(0)
    A0, B0 = A - ma, B - mb
    U, Sv, Vt = np.linalg.svd((B0 * w[:, None]).T @ A0)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    Q = U @ D @ Vt
    s = (Sv * np.diag(D)).sum() / (w[:, None] * A0 ** 2).sum()
    return Q, s, mb - s * Q @ ma


def smooth_warp(src, dst, lam):
    """A smooth bending of space that takes the points src to dst (a thin-plate spline; lam > 0 lets it miss
    each by a little rather than kink). -> a function for any points (M,3)."""
    n = len(src)
    A = np.zeros((n + 4, n + 4))
    A[:n, :n] = -np.linalg.norm(src[:, None] - src[None], axis=-1) + lam * np.eye(n)
    A[:n, n:] = np.c_[np.ones(n), src]
    A[n:, :n] = A[:n, n:].T
    rhs = np.zeros((n + 4, 3)); rhs[:n] = dst
    coef = np.linalg.solve(A, rhs)
    return lambda q: -np.linalg.norm(q[:, None] - src[None], axis=-1) @ coef[:n] + np.c_[np.ones(len(q)), q] @ coef[n:]


def surface_samples(verts, faces, per=4):
    """Points spread evenly inside every triangle: positions, face index, barycentric coordinates."""
    g = np.array([[i, j, per - i - j] for i in range(per + 1) for j in range(per + 1 - i)], np.float64)
    g = (g + 1 / 3) / (per + 1)
    fi = np.repeat(np.arange(len(faces)), len(g))
    ba = np.tile(g, (len(faces), 1))
    return (verts[faces[fi]] * ba[..., None]).sum(1), fi, ba


def regions(X, ids):
    """A part of the face for each landmark, from where it sits relative to the eyes, the nose tip and the
    lips. Only used to report what moves; the solve does not use it."""
    g = lambda n: X[ids.index(KP[n])]
    eyeL, eyeR = (g("l_inner_eye") + g("l_outer_eye")) / 2, (g("r_inner_eye") + g("r_outer_eye")) / 2
    iod = np.linalg.norm(eyeL - eyeR)                    # distance between the eyes: the unit below
    eye_y, mid = (eyeL[1] + eyeR[1]) / 2, (eyeL[0] + eyeR[0]) / 2
    lips = (g("center_of_upper_inner_lip") + g("center_of_lower_inner_lip")) / 2
    out = []
    for p in X:
        dx, dy = abs(p[0] - mid) / iod, (p[1] - eye_y) / iod
        de = min(np.linalg.norm(p - eyeL), np.linalg.norm(p - eyeR)) / iod
        dl = (p[1] - lips[1]) / iod
        if dx > 0.95:
            out.append("ears")
        elif de < 0.4 and -0.2 < dy < 0.17:
            out.append("eyes and lids")
        elif 0.17 <= dy < 0.65:
            out.append("brows")
        elif dy >= 0.65:
            out.append("forehead")
        elif dl < -0.35:
            out.append("chin and jaw")
        elif abs(dl) <= 0.35 and dx < 0.6:
            out.append("lips")
        elif dx < 0.35:
            out.append("nose")
        else:
            out.append("cheeks")
    return out


def _project(X, R, t, f, cxy):
    """X (N,K,3) or (K,3) rest points -> frame px (N,K,2) and depth (N,K)."""
    Xc = torch.einsum("nij,nkj->nki", R, X.expand(R.shape[0], -1, -1) if X.dim() == 2 else X) + t[:, None]
    return f[:, None, None] * Xc[..., :2] / Xc[..., 2:3] + cxy[:, None], Xc[..., 2]


def _lbfgs(params, closure, rounds=40):
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=25, history_size=30, line_search_fn="strong_wolfe")
    last = None
    for _ in range(rounds):
        v = float(opt.step(closure).detach())
        if last is not None and abs(last - v) < 1e-7 * max(1.0, abs(last)):
            break
        last = v
    return last


def solve_head(subject: Path, log=print):
    """One solve over every picked frame: head/solve.npz.

    Unknowns: where each landmark sits on this person's head (a free 3D point each, in the body's
    rest pose), each frame's head rotation, translation and zoom, and how the face moves: RANK
    patterns of landmark motion with one strength per frame. Landmarks that fit a rigid head set the
    pose (each landmark counts by how well it fits one, which is learned from the frames); the pose is
    then held, and what it leaves over (lips, jaw, brows, lids) is explained by the patterns.
    Landmarks hidden behind something (a microphone, a hand) are left out. The saved shape is the face
    at rest (mouth closed); each frame's strengths say how it differs from that."""
    from scipy.spatial import cKDTree
    from .body_model import axis_angle_to_matrix
    out = head_dir(subject)
    rows = load_frames(subject)
    z = np.load(out / "landmarks.npz")
    kp, noise, box = z["kp"][:, SOLVE_KP], z["noise"][:, SOLVE_KP], z["box"]
    ids = list(SOLVE_KP)
    N, K_ = kp.shape[:2]
    S = head_setup(subject)
    R0, t0, f0, V = fit_poses(S, rows)
    cxy = np.array([[r["size_w"] / 2, r["size_h"] / 2] for r in rows], np.float64)
    conf = kp[..., 2] > 0.5
    clear = on_head(subject, kp[..., :2])
    log(f"head solve: {100 * (conf & ~clear).sum() / max(conf.sum(), 1):.0f}% of the confident landmarks sit on something "
        f"that is not the head and are left out")
    conf = conf & clear
    mm = MM_FACE / box[:, 2:3]                                   # rough mm per px, for the noise weights
    w_obs = conf / (1.0 + (noise * mm / 0.5) ** 2)

    # 1. a first guess of where the landmarks sit: rays onto the registered generic head, median over frames
    P, hit = lift(S, V, f0, cxy, kp[..., :2].astype(np.float64), conf)
    L, seen = np.zeros((K_, 3)), np.zeros(K_, bool)
    for k in range(K_):
        h = np.where(hit[:, k])[0]
        if len(h) >= 8:
            L[k], seen[k] = np.median(P[h, k], 0), True
    use = seen & ((w_obs > 0.3).sum(0) >= 12)
    log(f"head solve: {N} frames, {use.sum()} of {K_} landmarks seen often enough")
    R0, t0, n_pnp = pnp_poses(L, use, kp, conf, f0, cxy, R0, t0)
    log(f"head solve: {n_pnp} frames start from a pose solved from their own landmarks (better than the registered one)")

    dd = torch.float64
    uv = torch.tensor(kp[..., :2], dtype=dd)
    R0t, cx = torch.tensor(R0, dtype=dd), torch.tensor(cxy, dtype=dd)
    # Each frame's camera: how big the head is in the picture (px per metre), where its centre is, and how
    # much perspective there is (one over the camera's distance). A head filmed from far away shows almost
    # none, and then the picture cannot tell how far: a guess that is too close bends the head, one that is
    # too far does not. So every frame starts far away, and the solve brings the camera closer only where
    # the landmarks show perspective.
    centre = torch.tensor(L[use].mean(0), dtype=dd)
    hc = np.einsum("nij,j->ni", R0, centre.numpy()) + t0                  # the head's centre in each camera
    d_reg = hc[:, 2].copy()
    hold = torch.tensor([(int(r["frame"]) * 2654435761 % 2 ** 32) % HOLD == 0 for r in rows])
    train = ~hold
    allf = torch.ones(N, dtype=torch.bool)

    X = torch.tensor(L, dtype=dd).requires_grad_(True)
    rot = torch.zeros(N, 3, dtype=dd, requires_grad=True)
    tau = torch.tensor(hc[:, :2], dtype=dd).requires_grad_(True)
    ls = torch.tensor(np.log(f0 / hc[:, 2]), dtype=dd).requires_grad_(True)
    lk0 = float(np.log(1.0 / FAR))
    lk = torch.full((N,), lk0, dtype=dd, requires_grad=True)     # log of one over the camera's distance
    rank = min(RANK, int(train.sum()) - 1)
    B = torch.zeros(rank, K_, 3, dtype=dd, requires_grad=True)
    e = torch.zeros(N, rank, dtype=dd, requires_grad=True)
    sig = torch.full((K_,), 2.0, dtype=dd)                       # mm: how well each landmark fits a rigid head
    scale = sig.clone()                                          # mm: the size of miss that starts to count as an outlier
    Wt = torch.zeros(N, K_, dtype=dd)

    def balance():
        """Landmarks crowd around the eyes and lips: each counts less the more neighbours it has, so every
        part of the face has the same say."""
        Xn = X.detach().numpy()
        d2 = ((Xn[:, None] - Xn[None]) ** 2).sum(-1)
        dens = (np.exp(-d2 / (2 * NEAR ** 2)) * use[None]).sum(1)
        Wt.copy_(torch.tensor(w_obs * (use / np.maximum(dens, 1.0))[None], dtype=dd))

    def residual(with_expr):
        R = R0t @ axis_angle_to_matrix(rot)
        Xi = X[None] + (torch.einsum("nr,rkc->nkc", e, B) if with_expr else 0.0)
        Xc = torch.einsum("nij,nkj->nki", R, (Xi - centre).expand(N, -1, -1))
        sc = torch.exp(ls)[:, None, None]
        p = sc * (Xc[..., :2] + tau[:, None]) / (1 + torch.exp(lk)[:, None, None] * Xc[..., 2:3]) + cx[:, None]
        return (p - uv) / sc.detach() * 1000.0                                          # mm at the head

    def loss(with_expr, frames):
        r2 = (residual(with_expr) ** 2).sum(-1)
        s2 = (scale ** 2)[None]
        # rigid stage: big misses count for little (they are movement). Movement stage: they keep pulling.
        rho = (2 * (torch.sqrt(1 + r2 / s2) - 1) if with_expr else torch.log1p(r2 / s2)) * s2
        wk = Wt / s2
        return (rho * wk)[frames].sum() / wk[frames].sum().clamp(min=1e-9)

    def misses(with_expr):
        with torch.no_grad():
            return residual(with_expr).norm(dim=-1).numpy(), (w_obs > 0.3) & use[None]

    def report(tag, with_expr):
        r, m = misses(with_expr)
        st = ((sig.numpy() <= STEADY) & use)[None] & m
        for name, sel in (("solved", train.numpy()), ("held out", hold.numpy())):
            a, b = r[m & sel[:, None]], r[st & sel[:, None]]
            log(f"head solve: {tag:26s} frames {name:8s}: all landmarks {np.median(a):.2f} mm (90%: {np.percentile(a, 90):.2f})"
                + (f"; steady ones {np.median(b):.2f} mm" if len(b) else ""))

    def update_sigma():
        r, m = misses(False)
        m = m & train.numpy()[:, None]
        for k in np.where(use)[0]:
            if m[:, k].sum() >= 8:
                sig[k] = float(np.clip(1.4826 * np.median(r[m[:, k], k]), SIGMA_MIN, SIGMA_MAX))
        scale.copy_(sig)

    def run(params, fn):
        def closure():
            for p_ in params:
                p_.grad = None
            v = fn()
            v.backward()
            return v
        return _lbfgs(params, closure)

    prior = lambda: 1e-3 * ((lk - lk0) ** 2).mean()
    balance()
    report("registered poses", False)
    # 2. a rigid head: poses to the first guess (every frame), then shape and poses together
    run([rot, tau, ls], lambda: loss(False, allf))
    update_sigma()
    for it in range(5):
        run([X, rot, tau, ls, lk], lambda: loss(False, train) + prior())
        run([rot, tau, ls, lk], lambda: loss(False, hold) + prior())       # held-out frames: pose only
        update_sigma()
        balance()
    sig_rigid = sig.clone()
    steady = (sig.numpy() <= STEADY) & use
    report("free shape, rigid head", False)
    log(f"head solve: {int(steady.sum())} landmarks fit a rigid head to {STEADY} mm or better, {int(((sig.numpy() <= 2.0) & use).sum())} to 2 mm; "
        f"{int(((sig.numpy() > 2.0) & use).sum())} miss it by more")

    # 3. how the face moves: patterns for what the rigid head leaves over. The poses stay as they are, so
    #    the patterns cannot pass a turn of the head off as a movement of the face
    nt = int(train.sum())
    with torch.no_grad():
        R = R0t @ axis_angle_to_matrix(rot)
        r = -residual(False) / 1000.0                                     # m, image plane: what would close the gap
        d3 = torch.einsum("nji,nkj->nki", R, torch.cat([r, torch.zeros(N, K_, 1, dtype=dd)], -1))   # in the head's frame
        Mx = (d3 * ((Wt > 0) & torch.tensor(w_obs > 0.3))[..., None])[train].reshape(nt, -1)
        U, Sv, Vh = torch.linalg.svd(Mx, full_matrices=False)
        B.copy_((Vh[:rank] * (Sv[:rank] / np.sqrt(nt))[:, None]).reshape(rank, K_, 3))
        e[train] = U[:, :rank] * np.sqrt(nt)
        scale.fill_(1.0)
        balance()
    ridge = lambda: 1e-3 * (e ** 2).mean() + 1e-2 * ((B * 1000) ** 2).mean() / 25.0
    for it in range(2):
        run([B, e], lambda: loss(True, train) + ridge())
    run([e], lambda: loss(True, hold) + ridge())                          # held-out frames: strengths only
    report("with the face's movement", True)

    # 4. the face at rest: the frames where the lips are closest together
    r, m = misses(True)
    per_frame = np.array([np.median(r[i][m[i]]) if m[i].sum() >= 20 else np.nan for i in range(N)])
    with torch.no_grad():
        off = torch.einsum("nr,rkc->nkc", e, B).numpy()
        Xn, Bn, en = X.numpy().copy(), B.numpy().copy(), e.numpy().copy()
    ia, ib = ids.index(KP["center_of_upper_inner_lip"]), ids.index(KP["center_of_lower_inner_lip"])
    gap = np.linalg.norm((Xn[ia] + off[:, ia]) - (Xn[ib] + off[:, ib]), axis=1) * 1000
    cand = np.where(m[:, ia] & m[:, ib] & (np.nan_to_num(per_frame, nan=99) < np.nanpercentile(per_frame, 70)))[0]
    if len(cand) < 16:
        cand = np.where(np.isfinite(per_frame))[0]
    closed = cand[np.argsort(gap[cand])[:max(8, len(cand) // 8)]]
    e0 = np.median(en[closed], 0)
    Xn = Xn + np.einsum("r,rkc->kc", e0, Bn)
    en = en - e0
    off = np.einsum("nr,rkc->nkc", en, Bn)
    log(f"head solve: lips {np.median(gap[closed]):.1f} mm apart in the {len(closed)} most closed frames, which give the face at rest "
        f"(all frames: median {np.median(gap[cand]):.1f} mm, widest tenth over {np.percentile(gap[cand], 90):.1f} mm)")

    # 5. settle the frame of reference: put the solved cloud on the generic head (rotation, shift, size) by
    #    the points the landmark set and the body model both name (eye corners, lids, nose, mouth, ears)
    from .face_corr import face_pairs
    from .paths import smplx_path
    pairs = face_pairs(smplx_path(S["fit"]["gender"]), S["model"].v_template.numpy())
    pairs += [(KP["left_ear"], int(S["model"].landmark_ids[1])), (KP["right_ear"], int(S["model"].landmark_ids[2]))]
    pk = [(ids.index(a_), v) for a_, v in pairs if a_ in ids and use[ids.index(a_)]]
    ak, av = np.array([k for k, _ in pk]), S["rest"][[v for _, v in pk]]
    w = np.ones(len(ak))
    for it in range(10):
        Qt, st, ct = similarity(Xn[ak], av, w)
        d = np.linalg.norm(st * Xn[ak] @ Qt.T + ct - av, axis=1)
        w = 1 / (1 + (d / 0.004) ** 2)
    Xa = st * Xn @ Qt.T + ct
    Ba = st * np.einsum("ij,rkj->rki", Qt, Bn)
    with torch.no_grad():
        Rs = (R0t @ axis_angle_to_matrix(rot)).numpy()
        dist = torch.exp(-lk).clamp(0.3, 60.0).numpy()                    # m, in the solve's own units
        fn = (torch.exp(ls).numpy() * dist)
        ts = np.c_[tau.numpy(), dist] - np.einsum("nij,j->ni", Rs, centre.numpy())
    Rn = Rs @ Qt.T
    tn = st * ts - np.einsum("nij,j->ni", Rn, ct)
    # which point of the generic surface each landmark belongs to: bend the cloud smoothly so the named
    # points meet their counterparts, then take the nearest point of the skin
    warp = smooth_warp(Xa[ak], av, 0.002)
    Xw = warp(Xa)
    eye = S["eye_w"][S["faces"]].max(1) > 0.5
    pts, pf, pb = surface_samples(S["rest"], S["faces"])
    skin_idx = np.where(~eye[pf])[0]
    d_all, _ = cKDTree(pts).query(Xw)
    d_skin, j = cKDTree(pts[skin_idx]).query(Xw)
    att = skin_idx[j]
    on_eye = d_all < d_skin - 0.0015                             # sits on an eyeball (iris, pupil), not on skin
    apart = np.linalg.norm(Xa - (S["rest"][S["faces"][pf[att]]] * pb[att][..., None]).sum(1), axis=1)[use & ~on_eye] * 1000
    log(f"head solve: {len(ak)} named points tie the cloud to the generic head (they meet to {np.median(d) * 1000:.1f} mm, size x{st:.3f}); "
        f"this head's landmarks sit {np.median(apart):.1f} mm from the generic head's (90%: {np.percentile(apart, 90):.1f} mm); "
        f"camera distance: median {np.median(dist * st):.1f} m, nearest tenth under {np.percentile(dist * st, 10):.1f} m, furthest tenth over "
        f"{np.percentile(dist * st, 90):.1f} m (every frame started at {FAR:.0f} m; the registered focal lengths meant {np.median(d_reg):.1f} m)")

    # what moves, by part of the face
    reg = np.array(regions(Xa, ids))
    amp = np.linalg.norm(off * st, axis=-1) * 1000               # (N,K) mm away from the face at rest
    rr, mk = misses(True)
    log("head solve: part of the face: landmarks, of which steady; how far they sit from the face at rest (median frame, "
        "top tenth of frames); what the solve still misses")
    for name in ("ears", "nose", "forehead", "eyes and lids", "cheeks", "brows", "lips", "chin and jaw"):
        ks = np.where((reg == name) & use)[0]
        if len(ks) == 0:
            continue
        a = amp[:, ks]
        log(f"head solve:   {name:14s} {len(ks):3d}, {int(steady[ks].sum()):3d} steady; {np.median(a):5.1f} mm, {np.percentile(a, 90):5.1f} mm; "
            f"{np.median(rr[:, ks][mk[:, ks]]):.2f} mm")
    np.savez(out / "solve.npz", X=Xa, B=Ba, e=en, R=Rn, t=tn, f=fn, cxy=cxy, use=use, steady=steady,
             sigma_rigid=sig_rigid.numpy(), att_f=pf[att], att_b=pb[att], on_eye=on_eye, hold=hold.numpy(),
             frame_error=per_frame, kp_ids=SOLVE_KP, lip_gap=gap, closed=closed, region=reg, vis=m)
    log(f"head solve: frame error (median landmark miss) median {np.nanmedian(per_frame):.2f} mm, worst tenth over "
        f"{np.nanpercentile(per_frame, 90):.2f} mm; saved {out / 'solve.npz'}")
    return per_frame


# ------------------------------------------------------------------ skull and jaw
JAW_JOINT = 22
JAW_OPEN = 40.0        # degrees: as far as a jaw opens
JAW_SIDE = 4.0         # degrees: the jaw turns about its hinge; this much sideways turn or twist is already a lot
JAW_SLIDE = 0.004      # m: and it slides this much
JAW_RANK = 6           # what skull and jaw leave over (brows, lids, lips): this many patterns


def jaw_turn(rot):
    """The solve's three numbers per frame are the jaw's turn as an axis-angle: about the hinge (x), which
    the solve keeps between closed and JAW_OPEN, and a little sideways and twist."""
    return rot


def jaw_move(X, piv, rot, slide):
    """Where points X (K,3) go when the jaw turns (rot: the solve's numbers, see jaw_turn) about piv and
    slides: (N,K,3)."""
    from .body_model import axis_angle_to_matrix
    Rj = axis_angle_to_matrix(jaw_turn(rot))
    return torch.einsum("nij,kj->nki", Rj, X - piv) + piv + slide[:, None]


def solve_jaw(subject: Path, log=print, rank=JAW_RANK):
    """The head as two rigid parts and what lies over them: head/jaw.npz.

    The first solve let the face move in 12 free patterns over a head whose pose was fitted to skin that
    itself moves. Here the skull carries the pose; the jaw is one rigid part on a joint (a turn about its
    hinge, a little sideways turn and slide); each landmark follows the jaw by a share between 0 and 1
    (from the body model's skinning to begin with); a few patterns are left for brows, lids and lips.
    Fitted to the same 2D landmarks, and judged on the frames held out."""
    from .body_model import axis_angle_to_matrix
    out = head_dir(subject)
    z = np.load(out / "solve.npz"); m = np.load(out / "mesh.npz")
    S = head_setup(subject)
    dd = torch.float64
    use = z["use"]
    ks = np.where(use)[0]
    lm = np.load(out / "landmarks.npz")
    kp, noise = lm["kp"][:, SOLVE_KP][:, ks], lm["noise"][:, SOLVE_KP][:, ks]
    uv = torch.tensor(kp[..., :2], dtype=dd)
    # every confident landmark on the head counts, by how steady it was found (as in the first solve);
    # the reports below are over the steadily found ones, as the first solve's are
    conf = (kp[..., 2] > 0.5) & on_head(subject, kp[..., :2])
    w_obs = conf / (1.0 + (noise * (MM_FACE / lm["box"][:, 2:3]) / 0.5) ** 2)
    mask = torch.tensor(w_obs, dtype=dd)
    clean = w_obs > 0.3
    N, K_ = uv.shape[:2]
    wj = S["model"].weights.numpy()[:, JAW_JOINT][m["ids"]]
    om0 = (wj[m["faces"][z["att_f"]]] * z["att_b"]).sum(1)[ks]
    lips = z["region"][ks] == "lips"
    if lips.any():
        Xl = z["X"][ks][lips]                                             # at rest, lips closed: the line between them
        mid = np.median(Xl[:, 1])
        om0[lips] = np.where(Xl[:, 1] < mid - 0.002, 0.9, np.where(Xl[:, 1] > mid + 0.002, 0.05, 0.5))
    piv0 = torch.tensor((S["model"].J_regressor.numpy() @ S["rest"])[JAW_JOINT], dtype=dd)
    hold = torch.tensor(z["hold"]); train = ~hold
    R0 = torch.tensor(z["R"], dtype=dd); t0 = torch.tensor(z["t"], dtype=dd)
    f = torch.tensor(z["f"], dtype=dd); cxy = torch.tensor(z["cxy"], dtype=dd)
    X0 = torch.tensor(z["X"][ks], dtype=dd)
    old = torch.tensor(np.einsum("nr,rkc->nkc", z["e"], z["B"])[:, ks], dtype=dd)

    # the nose and the ears sit on the skull: no pattern may move them, or the patterns would pass a turn
    # of the head off as a movement of the face. They carry the skull's pose.
    soft = torch.tensor(~np.isin(z["region"][ks], ("nose", "ears")), dtype=dd)
    X = X0.clone().requires_grad_(True)
    drot = torch.zeros(N, 3, dtype=dd, requires_grad=True); dt = torch.zeros(N, 3, dtype=dd, requires_grad=True)
    jrot = torch.zeros(N, 3, dtype=dd); jrot[:, 0] = np.radians(3.0)         # slightly open: it can go either way from here
    jrot.requires_grad_(True); jsl = torch.zeros(N, 3, dtype=dd, requires_grad=True)
    piv = piv0.clone().requires_grad_(True)
    lom = torch.logit(torch.tensor(om0, dtype=dd).clamp(0.03, 0.97)).requires_grad_(True)
    B = (1e-4 * torch.randn(rank, K_, 3, dtype=dd, generator=torch.Generator().manual_seed(0))).requires_grad_(True)
    e = torch.zeros(N, rank, dtype=dd, requires_grad=True)

    def shape(kind):
        if kind == "old":
            return X0[None] + old
        om = torch.sigmoid(lom)[None, :, None]
        Xi = X[None] + om * (jaw_move(X, piv, jrot, jsl) - X[None])
        return Xi + (torch.einsum("nr,rkc->nkc", e, B * soft[None, :, None]) if rank else 0.0)

    def residual(kind):
        R = R0 if kind == "old" else R0 @ axis_angle_to_matrix(drot)
        t = t0 if kind == "old" else t0 + dt
        Pc = torch.einsum("nij,nkj->nki", R, shape(kind)) + t[:, None]
        p = f[:, None, None] * Pc[..., :2] / Pc[..., 2:3] + cxy[:, None]
        return (p - uv) / (f / t0[:, 2])[:, None, None] * 1000.0             # mm at the head

    def loss(frames):
        r2 = (residual("new") ** 2).sum(-1)
        rho = 2 * (torch.sqrt(1 + r2) - 1)
        data = (rho * mask)[frames].sum() / mask[frames].sum().clamp(min=1)
        side = np.radians(JAW_SIDE)
        # (only over the frames being fitted: the others must not be pulled back to nothing meanwhile)
        pri = ((jrot[frames][:, 1:] / side) ** 2).mean() + ((jsl[frames] / JAW_SLIDE) ** 2).mean() + ((piv - piv0) / 0.015).pow(2).sum() \
            + 0.2 * ((torch.sigmoid(lom) - torch.tensor(om0, dtype=dd)) ** 2).mean() / 0.3 ** 2 \
            + ((drot[frames] / np.radians(3.0)) ** 2).mean() + ((dt[frames] / 0.003) ** 2).mean() \
            + 50 * (torch.relu(jrot[frames][:, 0] - np.radians(JAW_OPEN)) + torch.relu(-jrot[frames][:, 0])).pow(2).mean() / np.radians(1.0) ** 2 \
            + ((X - X0) / 0.001).pow(2).mean()                                # the face at rest stays the closed-lips one
        rid = (1e3 * torch.einsum("nr,rkc->nkc", e[frames], B * soft[None, :, None])).pow(2).mean() if rank else 0.0     # per mm^2
        return data + 0.02 * pri + 0.1 * rid

    def run(params, frames):
        def closure():
            for p_ in params:
                p_.grad = None
            v = loss(frames)
            v.backward()
            return v
        return _lbfgs(params, closure)

    def report(tag, kind):
        with torch.no_grad():
            r = residual(kind).norm(dim=-1).numpy()
        mk = clean
        a, b_ = r[mk & train.numpy()[:, None]], r[mk & hold.numpy()[:, None]]
        log(f"head jaw: {tag:34s} solved frames {np.median(a):.2f} mm (90%: {np.percentile(a, 90):.2f}); held out {np.median(b_):.2f} mm (90%: {np.percentile(b_, 90):.2f})")
        return r

    report("first solve (12 free patterns)", "old")
    allf = torch.ones(N, dtype=torch.bool)
    run([jrot, jsl], allf)                                                   # the jaw alone, on the first solve's poses
    report("jaw on the first solve's poses", "new")
    per_frame = [jrot, jsl, drot, dt] + ([e] if rank else [])
    shared = [X, piv, lom] + ([B] if rank else [])
    run([jrot, jsl, drot, dt], allf)                                         # skull and jaw first: the patterns get what these leave
    report("skull and jaw, no patterns", "new")
    for it in range(4):
        run(per_frame + (shared if it else [piv, lom] + ([B] if rank else [])), train)   # the face at rest joins from the second round
        run(per_frame, hold)                                                 # held-out frames: their own pose, jaw and strengths only
    r = report(f"skull, jaw and {rank} patterns", "new")
    with torch.no_grad():
        om = torch.sigmoid(lom).numpy()
        ang = np.degrees(jaw_turn(jrot).numpy())
        left = (torch.einsum("nr,rkc->nkc", e, B * soft[None, :, None]).norm(dim=-1).numpy() * 1000) if rank else np.zeros((N, K_))
        jm = (torch.sigmoid(lom)[None, :, None] * (jaw_move(X, piv, jrot, jsl) - X[None])).norm(dim=-1).numpy() * 1000
        R = (R0 @ axis_angle_to_matrix(drot)).numpy(); t = (t0 + dt).numpy()
    reg = z["region"][ks]
    log(f"head jaw: the jaw opens {np.median(np.abs(ang[:, 0])):.1f} degrees at the median frame, {np.percentile(np.abs(ang[:, 0]), 95):.1f} (95%); sideways and twist "
        f"{np.median(np.abs(ang[:, 1:])):.1f} degrees; slide {np.median(np.linalg.norm(jsl.detach().numpy(), axis=1)) * 1000:.1f} mm; "
        f"joint moved {np.linalg.norm((piv - piv0).detach().numpy()) * 1000:.0f} mm from the generic head's; skull pose changed by "
        f"{np.median(np.degrees(np.linalg.norm(drot.detach().numpy(), axis=1))):.2f} degrees, {np.median(np.linalg.norm(dt.detach().numpy(), axis=1)) * 1000:.2f} mm")
    for name in ("chin and jaw", "lips", "brows", "eyes and lids", "nose", "ears"):
        k = reg == name
        if k.any():
            log(f"head jaw:   {name:14s} follows the jaw by {np.median(om[k]):.2f} (generic: {np.median(om0[k]):.2f}); moved by the jaw {np.median(jm[:, k]):.1f} mm, "
                f"by the patterns {np.median(left[:, k]):.1f} mm (median frame); left over {np.median(r[:, k][clean[:, k]]):.2f} mm")
    def full(a, per_point):
        """Back onto all the landmarks (the solve used some): a has the used ones along its point axis."""
        a = np.asarray(a, np.float64)
        o = np.zeros(a.shape[:-2] + (len(use), 3) if per_point else a.shape[:-1] + (len(use),))
        if per_point:
            o[..., ks, :] = a
        else:
            o[..., ks] = a
        return o
    # the same for every vertex of the mesh: its share of the jaw (the body model's, corrected where the
    # landmarks say otherwise: the lips), the patterns, and the face at rest
    hm = HeadMesh(S, z["att_f"], z["att_b"], use & ~z["on_eye"])
    with torch.no_grad():
        Xf, omf, Bf = full(X.numpy(), True), full(om, False), full((B * soft[None, :, None]).numpy(), True) if rank else np.zeros((0, len(use), 3))
    wv = S["model"].weights.numpy()[:, JAW_JOINT][m["ids"]]
    d_om = omf[hm.ks] - hm.Am @ wv
    v_omega = np.clip(wv + hm.spread(np.stack([d_om, d_om * 0, d_om * 0], 1), carry_eyes=False)[:, 0], 0, 1)
    v_omega[hm.eye] = 0.0
    v_patterns = np.stack([hm.spread(Bf[r][hm.ks], carry_eyes=False) for r in range(len(Bf))]) if rank else np.zeros((0, len(wv), 3))
    v_verts = m["verts"] + hm.spread(Xf[hm.ks] - z["X"][hm.ks])
    log(f"head jaw: on the mesh, {int((v_omega > 0.5).sum())} of {len(wv)} vertices go with the jaw; the face at rest moved "
        f"{np.median(np.linalg.norm(v_verts - m['verts'], axis=1)) * 1000:.2f} mm from the first solve's")
    with torch.no_grad():
        np.savez(out / "jaw.npz", v_omega=v_omega, v_patterns=v_patterns, v_verts=v_verts, X=full(X.numpy(), True), omega=full(om, False), pivot=piv.numpy(), rot=jaw_turn(jrot).numpy(), slide=jsl.numpy(),
                 B=full((B * soft[None, :, None]).numpy(), True) if rank else np.zeros((0, len(use), 3)), e=e.numpy(), R=R, t=t, frame_error=np.nanmedian(np.where(clean, r, np.nan), 1))


# ------------------------------------------------------------------ mesh
def _laplacian(faces, n):
    import scipy.sparse as sp
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n))
    A = (A + A.T).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    return sp.diags(np.where(deg > 0, 1.0, 0.0)) - sp.diags(1.0 / np.maximum(deg, 1)) @ A


class HeadMesh:
    """The head's vertices and faces, and a solver that spreads landmark moves smoothly over the skin.
    The eyeballs are separate balls: they are not bent, they follow the skin around them."""

    def __init__(self, S, att_f, att_b, use, smooth=0.15, pin=30.0):
        import scipy.sparse as sp
        from scipy.sparse.linalg import factorized
        ids = np.unique(S["faces"])
        self.ids = ids
        loc = -np.ones(len(S["rest"]), np.int64); loc[ids] = np.arange(len(ids))
        self.faces = loc[S["faces"]]
        self.rest = S["rest"][ids]
        n = len(ids)
        self.eye = S["eye_w"][ids] > 0.5
        skin_f = self.faces[~self.eye[self.faces].any(1)]
        Lp = _laplacian(skin_f, n)
        ks = np.where(use)[0]
        tri = self.faces[att_f[ks]]
        self.ks = ks
        self.Am = sp.coo_matrix((att_b[ks].ravel(), (np.repeat(np.arange(len(ks)), 3), tri.ravel())), (len(ks), n)).tocsr()
        hw = S["head_w"][ids]                                    # the neck's lower edge stays with the body
        pinw = pin * np.clip((0.95 - hw) / 0.45, 0, 1) + 1e-3
        self.att_pts = self.Am @ self.rest
        M = self.Am.T @ self.Am + smooth * (Lp.T @ Lp) + sp.diags(pinw ** 2 * 1e-2 + self.eye * 1.0)
        self.solve = factorized(M.tocsc())
        # each eyeball follows the skin nearest to it
        from scipy.sparse.csgraph import connected_components
        ef = self.faces[self.eye[self.faces].all(1)]
        A = sp.coo_matrix((np.ones(len(ef) * 3), (ef.ravel(), ef[:, [1, 2, 0]].ravel())), (n, n))
        _, lab = connected_components(A, directed=False)
        skin = np.where(~self.eye)[0]
        self.balls = []
        for c in np.unique(lab[self.eye]):
            vs = np.where(self.eye & (lab == c))[0]
            near = skin[np.argsort(np.linalg.norm(self.rest[skin] - self.rest[vs].mean(0), axis=1))[:40]]
            self.balls.append((vs, near))

    def spread(self, moves, carry_eyes=True):
        """moves (len(ks),3): how far each landmark's point on the skin should go -> (n,3) per vertex."""
        rhs = self.Am.T @ moves
        d = np.stack([self.solve(rhs[:, c]) for c in range(3)], 1)
        for vs, near in self.balls:
            d[vs] = d[near].mean(0) if carry_eyes else 0.0
        return d


def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for c in range(3):
        np.add.at(n, f[:, c], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def fit_mesh(subject: Path, log=print):
    """The generic head moved onto the solved landmarks, with the face at rest: head/mesh.npz.
    Also how each movement pattern of the solve moves the whole surface."""
    out = head_dir(subject)
    z = np.load(out / "solve.npz")
    S = head_setup(subject)
    X, B = z["X"], z["B"]
    hm = HeadMesh(S, z["att_f"], z["att_b"], z["use"] & ~z["on_eye"])
    d = hm.spread(X[hm.ks] - hm.att_pts)
    verts = hm.rest + d
    miss = np.linalg.norm(hm.Am @ verts - X[hm.ks], axis=1) * 1000
    patterns = np.stack([hm.spread(B[r][hm.ks], carry_eyes=False) for r in range(len(B))])       # (RANK,n,3)
    np.savez(out / "mesh.npz", verts=verts, generic=hm.rest, faces=hm.faces, ids=hm.ids, patterns=patterns, eye=hm.eye)
    mv = np.linalg.norm(d, axis=1) * 1000
    log(f"head mesh: {len(verts)} vertices, {len(hm.ks)} landmarks pull on it; the surface moved {np.median(mv):.1f} mm at the median, "
        f"{np.percentile(mv, 99):.1f} mm at most (99%); it passes {np.median(miss):.2f} mm from the solved landmarks (90%: {np.percentile(miss, 90):.2f})")
    return verts


# ------------------------------------------------------------------ drawing
def raster(xy, zdepth, faces, shape, far_wins=False):
    """A depth-tested drawing of triangles: face index (-1: none) and barycentric coordinates per pixel.
    xy (V,2) pixel positions, zdepth (V,) the value tested (nearest wins, or the largest with far_wins)."""
    Hh, Ww = shape
    fid = -np.ones((Hh, Ww), np.int32)
    bary = np.zeros((Hh, Ww, 3), np.float32)
    zb = np.full((Hh, Ww), -np.inf if far_wins else np.inf, np.float32)
    T = xy[faces]                                       # (F,3,2)
    lo = np.floor(T.min(1)).astype(int); hi = np.ceil(T.max(1)).astype(int)
    d = (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 2, 0] - T[:, 0, 0]) * (T[:, 1, 1] - T[:, 0, 1])
    Z = zdepth[faces]
    for t in np.where((np.abs(d) > 1e-9) & (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < Ww) & (lo[:, 1] < Hh))[0]:
        x0, x1 = max(lo[t, 0], 0), min(hi[t, 0], Ww - 1)
        y0, y1 = max(lo[t, 1], 0), min(hi[t, 1], Hh - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        a = T[t]
        w1 = ((xs - a[0, 0]) * (a[2, 1] - a[0, 1]) - (a[2, 0] - a[0, 0]) * (ys - a[0, 1])) / d[t]
        w2 = ((a[1, 0] - a[0, 0]) * (ys - a[0, 1]) - (xs - a[0, 0]) * (a[1, 1] - a[0, 1])) / d[t]
        w0 = 1 - w1 - w2
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        zz = w0 * Z[t, 0] + w1 * Z[t, 1] + w2 * Z[t, 2]
        cur = zb[y0:y1 + 1, x0:x1 + 1]
        take = inside & ((zz > cur) if far_wins else (zz < cur))
        if take.any():
            cur[take] = zz[take]
            fid[y0:y1 + 1, x0:x1 + 1][take] = t
            bary[y0:y1 + 1, x0:x1 + 1][take] = np.stack([w0, w1, w2], -1)[take]
    return fid, bary, zb


def raster_fast(xy, zdepth, faces, shape):
    """As raster (nearest wins), for meshes of many small triangles: painted far to near, so two
    triangles that cross are not split exactly."""
    Hh, Ww = shape
    T = xy[faces]
    d = (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 2, 0] - T[:, 0, 0]) * (T[:, 1, 1] - T[:, 0, 1])
    fid = np.full((Hh, Ww), -1, np.int32)
    pts = np.round(np.clip(T, -1e5, 1e5) * 16).astype(np.int32)
    zf = zdepth[faces].mean(1)
    for t_ in np.argsort(-zf):
        if abs(d[t_]) > 1e-9:
            cv2.fillConvexPoly(fid, pts[t_], int(t_), lineType=cv2.LINE_8, shift=4)
    ok = fid >= 0
    ys, xs = np.where(ok)
    a = T[fid[ok]]; dd = d[fid[ok]]
    w1 = ((xs - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 2, 0] - a[:, 0, 0]) * (ys - a[:, 0, 1])) / dd
    w2 = ((a[:, 1, 0] - a[:, 0, 0]) * (ys - a[:, 0, 1]) - (xs - a[:, 0, 0]) * (a[:, 1, 1] - a[:, 0, 1])) / dd
    bary = np.zeros((Hh, Ww, 3), np.float32)
    bary[ok] = np.clip(np.stack([1 - w1 - w2, w1, w2], -1), 0, 1)
    bary[ok] /= bary[ok].sum(-1, keepdims=True)
    zb = np.full((Hh, Ww), np.inf, np.float32)
    zb[ok] = (zdepth[faces[fid[ok]]] * bary[ok]).sum(-1)
    return fid, bary, zb


def depth_picture(xy, z, faces, shape):
    """Depth of the nearest surface at each pixel (1e9 where there is none): triangles painted far to near."""
    zb = np.full(shape, 1e9, np.float32)
    zf = z[faces].mean(1)
    pts = np.round(xy[faces] * 16).astype(np.int32)
    for t in np.argsort(-zf):
        cv2.fillConvexPoly(zb, pts[t], float(zf[t]), lineType=cv2.LINE_8, shift=4)
    return zb


TEX_W, TEX_H = 2048, 1024      # the head unrolled around its vertical axis: about 0.28 mm per texel on the face


def unroll(verts, faces, face_only=None):
    """The head's surface unrolled like a label off a bottle: for each texel, the outermost point of the
    surface in that direction. -> face index, barycentric, the axis (x, z) and the height range used."""
    c = np.array([verts[:, 0].mean(), verts[:, 2].mean()])
    y0, y1 = verts[:, 1].min(), verts[:, 1].max()
    ang = np.arctan2(verts[:, 0] - c[0], verts[:, 2] - c[1])          # 0 straight ahead, the face in the middle
    rad = np.hypot(verts[:, 0] - c[0], verts[:, 2] - c[1])
    px = (ang / (2 * np.pi) + 0.5) * TEX_W
    py = (y1 - verts[:, 1]) / (y1 - y0) * (TEX_H - 1)
    A = ang[faces]
    wrap = (A.max(1) - A.min(1)) > np.pi                              # faces across the seam at the back
    xy = np.stack([px, py], 1)
    fid, bary, zb = raster(xy, rad, faces[~wrap], (TEX_H, TEX_W), far_wins=True)
    keep = np.where(~wrap)[0]
    fid = np.where(fid >= 0, keep[np.clip(fid, 0, None)], -1)
    return fid, bary, dict(c=c, y0=y0, y1=y1)


def surface_points(verts, faces, fid, bary):
    ok = fid >= 0
    P = np.zeros(fid.shape + (3,))
    P[ok] = (verts[faces[fid[ok]]] * bary[ok][..., None]).sum(1)
    return P, ok


# ------------------------------------------------------------------ masks
HEAD_CLASSES = ("Face_Neck", "Hair", "Lower_Lip", "Upper_Lip", "Lower_Teeth", "Upper_Teeth", "Tongue")
SKIN_CLASSES = ("Face_Neck", "Hair", "Lower_Lip", "Upper_Lip")       # what the texture takes colour from


@torch.no_grad()
def find_masks(subject: Path, log=print):
    """Which pixels of each picked frame are the head itself (not a microphone, a hand, the background):
    Sapiens' part labels on the same tight crop. head/masks.npz: label maps at half the model's size."""
    import torch.nn.functional as F
    from .sapiens import CLASSES, _model
    out = head_dir(subject)
    rows = load_frames(subject)
    box = np.load(out / "landmarks.npz")["box"]
    dev = "cuda"
    m = _model("seg", dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    seg = np.zeros((len(rows), H // 2, W // 2), np.uint8)
    Ms = np.zeros((len(rows), 2, 3), np.float32)
    t0 = time.time()
    for n, r in enumerate(rows):
        crop = cv2.imread(str(out / "crops" / str(r["crop"])))
        side = LM_CROP * box[n, 2]
        c = np.array([box[n, 0] - r["x0"], box[n, 1] - r["y0"] + LM_SHIFT * side])
        M = crop_matrix(c, side)
        img = cv2.warpAffine(crop, M, (W, H), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        x = torch.as_tensor(img[..., ::-1].copy(), device=dev).permute(2, 0, 1)[None].float() / 255
        with torch.autocast(dev, dtype=torch.bfloat16):
            lg = m(pixel_values=(x - mean) / std).logits.float()
        lg = F.interpolate(lg, (H // 2, W // 2), mode="bilinear", align_corners=False)
        seg[n] = lg.argmax(1)[0].byte().cpu().numpy()
        M2 = M.copy(); M2[:, 2] -= M[:, :2] @ np.array([r["x0"], r["y0"]], np.float32)   # frame px -> model input
        Ms[n] = M2 / 2                                                                 # -> stored label map
        if (n + 1) % 100 == 0:
            log(f"head masks: {n + 1} of {len(rows)} frames, {time.time() - t0:.0f}s")
    np.savez_compressed(out / "masks.npz", seg=seg, M=Ms, head_ids=np.array([CLASSES.index(c) for c in HEAD_CLASSES]))
    log(f"head masks: {len(rows)} frames in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ normals
NORMAL_SIZE = 512      # the normal model's input: a square picture of this side
NORMAL_MODEL = "david/normal-model-vitl16_384.onnx"


def normal_session():
    """DAViD's surface-normal model (MIT licence; Sapiens' normals were much softer on faces)."""
    import onnxruntime as ort
    from .paths import MODELS
    try:
        ort.preload_dlls()
    except Exception:
        pass
    so = ort.SessionOptions(); so.log_severity_level = 3
    return ort.InferenceSession(str(MODELS / NORMAL_MODEL), so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def normals_of(sess, bgr):
    """A square BGR picture (uint8, NORMAL_SIZE) -> unit normals (h,w,3), camera: x right, y down, z away.
    The picture and its mirror image, averaged."""
    x = (bgr.astype(np.float32) / 255).transpose(2, 0, 1)
    o = sess.run(None, {"input": np.stack([x, x[:, :, ::-1]])})[0]
    n = o[0] + o[1][:, :, ::-1] * np.array([-1, 1, 1], np.float32)[:, None, None]
    n = n.transpose(1, 2, 0) * np.array([1, -1, -1], np.float32)          # the model's axes -> the camera's
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)


def find_normals(subject: Path, log=print):
    """Which way the surface faces at every pixel of each picked frame: head/normals.npz (camera frame),
    with the matrix that takes frame pixels to each map. The face fills the model's input: that is
    where it gives most detail."""
    out = head_dir(subject)
    rows = load_frames(subject)
    box = np.load(out / "landmarks.npz")["box"]
    sess = normal_session()
    S = NORMAL_SIZE
    nrm = np.zeros((len(rows), S, S, 3), np.int8)
    Ms = np.zeros((len(rows), 2, 3), np.float32)
    t0 = time.time()
    for n, r in enumerate(rows):
        crop = cv2.imread(str(out / "crops" / str(r["crop"])))
        side = NORMAL_CROP * box[n, 2]
        k = S / side
        c = np.array([box[n, 0] - r["x0"], box[n, 1] - r["y0"]])
        M = np.float32([[k, 0, S / 2 - k * c[0]], [0, k, S / 2 - k * c[1]]])
        img = cv2.warpAffine(crop, M, (S, S), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        nrm[n] = np.clip(np.round(normals_of(sess, img) * 127), -127, 127)
        M2 = M.copy(); M2[:, 2] -= M[:, :2] @ np.array([r["x0"], r["y0"]], np.float32)   # frame px -> map
        Ms[n] = M2
        if (n + 1) % 100 == 0:
            log(f"head normals: {n + 1} of {len(rows)} frames, {time.time() - t0:.0f}s")
    np.savez_compressed(out / "normals.npz", normal=nrm, M=Ms)
    zoom = np.median(Ms[:, 0, 0])
    log(f"head normals: {len(rows)} frames in {time.time() - t0:.0f}s; the frame is enlarged x{zoom:.2f} at the median for the model")


# ------------------------------------------------------------------ relief
RELIEF_CLASSES = ("Face_Neck", "Lower_Lip", "Upper_Lip")    # bare skin: hair has no surface to speak of
RELIEF_ROUNDS = 2      # measure against the mesh, add, measure again against the result
RELIEF_MIN = 5         # frames that must see a texel
RELIEF_MAX = 0.02      # m: no relief beyond this
STEEP = 3.0            # a slope beyond this (depth per pixel) is likely a jump from one thing to another
ANCHOR_W = 0.05
PRIOR_W = 1.0 / 30     # per pixel (0.5 mm): shape beyond about 15 mm comes from the landmark mesh, finer shape from the normals


def integrate_normals(n, mask, anchors=None, prior=None):
    """A frame's normal map (h,w,3; camera: x right, y down, z away) -> depth over the mask, in pixels,
    up to an offset. Seen from far away, depth changes by -nx/nz per pixel across and -ny/nz down; the
    depth map whose slopes fit best is found in one linear solve. anchors: (pixel x, y, depth in pixels)
    of points whose depth is known, held to weakly: they fix the overall tilt that slopes leave loose.
    prior: a depth map (pixels; inf where unknown) that is right in the large but lacks detail. Slopes
    alone give a flattened relief (steep parts, which hold most of the depth, are under-read), so the
    result follows the prior over distances beyond about 1/PRIOR_W pixels and the slopes below that."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve
    Hh, Ww = mask.shape
    nc, lab = cv2.connectedComponents(mask.astype(np.uint8))
    if nc > 2:
        mask = lab == 1 + int(np.argmax(np.bincount(lab[lab > 0])[1:]))
    nzc = np.minimum(n[..., 2], -0.12)
    g = (-n[..., 0] / nzc, -n[..., 1] / nzc)
    idx = -np.ones((Hh, Ww), np.int64); idx[mask] = np.arange(mask.sum()); N = int(mask.sum())
    ri, ci, va, rhs = [], [], [], []
    k = 0
    for (dy, dx), gg in (((0, 1), g[0]), ((1, 0), g[1])):
        a_ = mask[:Hh - dy, :Ww - dx] & mask[dy:, dx:]
        ia, ib = idx[:Hh - dy, :Ww - dx][a_], idx[dy:, dx:][a_]
        gv = 0.5 * (gg[:Hh - dy, :Ww - dx][a_] + gg[dy:, dx:][a_])
        wt = 1.0 / (1.0 + (gv / STEEP) ** 2)
        e_ = np.arange(len(ia)) + k
        ri += [e_, e_]; ci += [ib, ia]; va += [wt, -wt]; rhs.append(gv * wt); k += len(ia)
    if anchors is not None and len(anchors):
        xi, yi = np.round(anchors[:, 0]).astype(int), np.round(anchors[:, 1]).astype(int)
        inb = (xi >= 0) & (xi < Ww) & (yi >= 0) & (yi < Hh)
        inb[inb] &= mask[yi[inb], xi[inb]]
        la = idx[yi[inb], xi[inb]]
        e_ = np.arange(len(la)) + k
        ri.append(e_); ci.append(la); va.append(np.full(len(la), ANCHOR_W)); rhs.append(anchors[inb, 2] * ANCHOR_W); k += len(la)
    if prior is not None:
        pm = mask & np.isfinite(prior)
        la = idx[pm]
        e_ = np.arange(len(la)) + k
        ri.append(e_); ci.append(la); va.append(np.full(len(la), PRIOR_W)); rhs.append(prior[pm] * PRIOR_W); k += len(la)
    A = sp.coo_matrix((np.concatenate(va), (np.concatenate(ri), np.concatenate(ci))), (k, N)).tocsr()
    zz = spsolve((A.T @ A + 1e-8 * sp.identity(N)).tocsc(), A.T @ np.concatenate(rhs))
    depth = np.zeros((Hh, Ww), np.float32); depth[mask] = zz
    return depth, mask


def _bilinear(img, u, v):
    """A one-channel picture's value at the points (u, v), between pixels."""
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - x0, v - y0
    return (img[y0, x0] * (1 - a) + img[y0, x0 + 1] * a) * (1 - b) + (img[y0 + 1, x0] * (1 - a) + img[y0 + 1, x0 + 1] * a) * b


def subdivide(faces, *per_vertex):
    """Every triangle into four (a new vertex in the middle of each edge). per_vertex: arrays whose
    vertex axis is the second-last ((n,3)) or (r,n,3); the new vertices get the mean of the edge's ends."""
    n = int(faces.max()) + 1
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    es = np.sort(e, 1)
    uniq, inv = np.unique(es, axis=0, return_inverse=True)
    mid = n + inv.reshape(3, -1).T                                   # (F,3): the new vertex on edges 01, 12, 20
    f = np.concatenate([np.stack([faces[:, 0], mid[:, 0], mid[:, 2]], 1), np.stack([mid[:, 0], faces[:, 1], mid[:, 1]], 1),
                        np.stack([mid[:, 2], mid[:, 1], faces[:, 2]], 1), mid])
    outs = []
    for x in per_vertex:
        x = np.asarray(x)
        if x.ndim == 1:
            outs.append(np.concatenate([x, x[uniq[:, 0]] & x[uniq[:, 1]]] if x.dtype == bool else [x, 0.5 * (x[uniq[:, 0]] + x[uniq[:, 1]])]))
        else:
            outs.append(np.concatenate([x, 0.5 * (x[..., uniq[:, 0], :] + x[..., uniq[:, 1], :])], -2))
    return (f, *outs)


def build_relief(subject: Path, log=print):
    """The surface between the landmarks, from every pixel: head/relief.npz and head/mesh_dense.npz.

    Each frame's normal map is turned into a depth map of the head as that frame sees it (nose, ears,
    brow, jaw: everything the frame shows). Laid over the mesh in that frame's pose and expression, it
    says how far the true skin is from the mesh at every point. Frames disagree (each has its own
    errors), so the median over the frames that see a point is kept."""
    V = Views(subject, log, relief=False)
    out, z, rows = V.out, V.z, V.rows
    nf = np.load(out / "normals.npz")
    nz, Mn = nf["normal"], nf["M"]
    skin = np.array([CLASSES.index(c) for c in RELIEF_CLASSES])
    hh, ww = TEX_H // 2, TEX_W // 2
    P0, Nn, ok, pat = V.P[::2, ::2], V.Nrm[::2, ::2], V.ok[::2, ::2], V.pat[:, ::2, ::2]
    use = z["use"]
    total = np.zeros((hh, ww), np.float32)
    t0 = time.time()
    depths = {}
    for rnd in range(RELIEF_ROUNDS):
        D = np.full((len(V.frames), hh, ww), np.nan, np.float16)
        fit_mm = []
        for j, i in enumerate(V.frames):
            r = rows[i]
            Ms = Mn[i]
            R, t = z["R"][i].astype(np.float32), z["t"][i].astype(np.float32)
            f_, cx, cy = float(z["f"][i]), float(z["cxy"][i, 0]), float(z["cxy"][i, 1])
            s_px = f_ / float(t[2]) * float(Ms[0, 0])                           # label-map pixels per metre
            if i not in depths:
                Xc = (z["X"] + np.tensordot(z["e"][i], z["B"], axes=(0, 0))) @ R.T + t
                lp = np.stack([f_ * Xc[:, 0] / Xc[:, 2] + cx, f_ * Xc[:, 1] / Xc[:, 2] + cy], 1) @ Ms[:, :2].T + Ms[:, 2]
                anc = np.concatenate([lp, ((Xc[:, 2] - t[2]) * s_px)[:, None]], 1)[use & ~z["on_eye"]]
                # the part labels, brought onto the normal map's grid
                T_ = np.vstack([Ms, [0, 0, 1]]) @ np.linalg.inv(np.vstack([V.Mseg[i], [0, 0, 1]]))
                m_ = cv2.warpAffine(np.isin(V.seg[i], skin).astype(np.uint8), T_[:2].astype(np.float32), (nz.shape[2], nz.shape[1]), flags=cv2.INTER_NEAREST)
                m_ = cv2.erode(m_, np.ones((5, 5), np.uint8)) > 0
                if m_.sum() < 2000:
                    depths[i] = None
                else:
                    depths[i] = integrate_normals(nz[i].astype(np.float32) / 127, m_, anc)
            if depths[i] is None:
                continue
            depth, m_ = depths[i]
            shift = np.tensordot(z["e"][i].astype(np.float32), pat, axes=(0, 0))
            Pc = (P0 + total[..., None] * Nn + shift) @ R.T + t
            u = f_ * Pc[..., 0] / Pc[..., 2] + cx
            v = f_ * Pc[..., 1] / Pc[..., 2] + cy
            su = (Ms[0, 0] * u + Ms[0, 1] * v + Ms[0, 2]).astype(np.float32)
            sv = (Ms[1, 0] * u + Ms[1, 1] * v + Ms[1, 2]).astype(np.float32)
            Zs = cv2.remap(depth, su, sv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) / s_px
            inm = cv2.remap(m_.astype(np.uint8), su, sv, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
            _, geo, w = V.view(i)
            val = inm & ok & (w[::2, ::2] > 0.3)
            if val.sum() < 3000:
                continue
            dz = Zs - (Pc[..., 2] - t[2])
            # the depth map floats: its offset and overall tilt against the mesh carry no information
            A_ = np.stack([np.ones(val.sum(), np.float32), su[val], sv[val]], 1)
            y = dz[val]; wt = np.ones(len(y), np.float32)
            for _ in range(3):
                co = np.linalg.lstsq(A_ * wt[:, None], y * wt, rcond=None)[0]
                res = y - A_ @ co
                wt = 1.0 / np.sqrt(1.0 + (res / 0.003) ** 2)
            cosv = -(Nn @ R.T)[..., 2]                                         # along the mesh's normal, not the line of sight
            d = np.full((hh, ww), np.nan, np.float32)
            d[val] = -(res * cosv[val])
            D[j] = d
            fit_mm.append(np.median(np.abs(res)) * 1000)
        cover = np.isfinite(D).sum(0)
        med = np.zeros((hh, ww), np.float32); mad = np.zeros((hh, ww), np.float32)
        for r0 in range(0, hh, 16):
            x = D[:, r0:r0 + 16].astype(np.float32)
            with np.errstate(all="ignore"):
                md = np.nanmedian(x, 0)
                mad[r0:r0 + 16] = np.nan_to_num(np.nanmedian(np.abs(x - md[None]), 0))
            med[r0:r0 + 16] = np.nan_to_num(md)
        good = cover >= RELIEF_MIN
        med = cv2.medianBlur(med, 3) * good
        # fade out towards where nothing was measured, so the surface has no step there
        fade = np.clip(cv2.GaussianBlur(good.astype(np.float32), (0, 0), 6.0) * 2 - 1, 0, 1)
        total = np.clip(total + med * fade, -RELIEF_MAX, RELIEF_MAX)
        log(f"head relief: round {rnd + 1}: {len(fit_mm)} frames; {100 * good[ok].mean():.0f}% of the surface measured by {int(np.median(cover[good]))} frames at the median; "
            f"the skin is {np.median(np.abs(med[good])) * 1000:.2f} mm from the mesh at the median, {np.percentile(np.abs(med[good]), 95) * 1000:.1f} mm (95%); "
            f"frames differ from their median by {np.median(mad[good]) * 1000:.2f} mm; {time.time() - t0:.0f}s")
    np.savez_compressed(out / "relief.npz", relief=total, cover=cover.astype(np.int16), scatter=mad)
    # a mesh fine enough to hold it
    m = V.m
    faces, verts, pats, eye, generic = subdivide(m["faces"], m["verts"], m["patterns"], m["eye"], m["generic"])
    faces, verts, pats, eye, generic = subdivide(faces, verts, pats, eye, generic)
    cyl = V.cyl
    ang = np.arctan2(verts[:, 0] - cyl["c"][0], verts[:, 2] - cyl["c"][1])
    rad = np.hypot(verts[:, 0] - cyl["c"][0], verts[:, 2] - cyl["c"][1])
    tu = np.clip((ang / (2 * np.pi) + 0.5) * TEX_W / 2, 0, ww - 1.001).astype(np.float32)
    tv = np.clip((cyl["y1"] - verts[:, 1]) / (cyl["y1"] - cyl["y0"]) * (TEX_H - 1) / 2, 0, hh - 1.001).astype(np.float32)
    rel = _bilinear(total, tu, tv)
    Pr = np.hypot(P0[..., 0] - cyl["c"][0], P0[..., 2] - cyl["c"][1]).astype(np.float32)
    outer = np.abs(_bilinear(Pr, tu, tv) - rad) < 0.003       # the map shows the outermost surface only
    vn = vertex_normals(verts, faces)
    base = verts.copy()
    verts = verts + (rel * outer * ~eye)[:, None] * vn
    np.savez(out / "mesh_dense.npz", verts=verts, base=base, faces=faces, patterns=pats.astype(np.float32), eye=eye, generic=generic)
    log(f"head relief: mesh of {len(verts)} vertices, {100 * (outer & ~eye).mean():.0f}% of them moved by the relief")
    return total


# ------------------------------------------------------------------ fusion
VOXEL = 0.001          # m
TRUNC = 0.004          # m: a frame says nothing about space further than this behind the surface it sees
FUSE_MIN = 3.0         # weight (about that many frames seeing squarely) a voxel needs to count
FUSE_ROUNDS = 3
DETAIL_SIGMA = 2.5     # voxels: shape finer than this comes from the best frames, coarser from all
SELECT_P = 6.0         # a frame showing a part of the head at 80% of the best frame's quality counts a quarter as much
FUSE_ODD = 0.001       # m: in the second round a frame this far from what the frames agreed on counts little
FIELD_REACH = 0.03     # m: how far from the skin the face's movement is still followed


def surface_nets(vol, known):
    """The surface where vol (D,H,W) crosses zero (negative: inside), among the cells whose 8 corners
    are all known. One vertex per crossed cell, at the mean of the crossings on its edges ("surface
    nets"). -> vertices (N,3) in voxel units, triangles (M,3), outward-facing."""
    D, H, W = vol.shape
    ins = vol < 0
    sl = lambda a, o: a[o[0]:D - 1 + o[0], o[1]:H - 1 + o[1], o[2]:W - 1 + o[2]]
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    allk = np.ones((D - 1, H - 1, W - 1), bool); n_in = np.zeros((D - 1, H - 1, W - 1), np.uint8)
    for o in corners:
        allk &= sl(known, o); n_in += sl(ins, o)
    active = allk & (n_in > 0) & (n_in < 8)
    cid = -np.ones(active.shape, np.int64); cid[active] = np.arange(active.sum())
    ci = np.argwhere(active)
    pos = np.zeros((len(ci), 3), np.float64); cnt = np.zeros(len(ci))
    for ax in range(3):
        for o in corners:
            if o[ax]:
                continue
            o1 = list(o); o1[ax] = 1
            v0 = vol[ci[:, 0] + o[0], ci[:, 1] + o[1], ci[:, 2] + o[2]].astype(np.float64)
            v1 = vol[ci[:, 0] + o1[0], ci[:, 1] + o1[1], ci[:, 2] + o1[2]].astype(np.float64)
            cross = (v0 < 0) != (v1 < 0)
            t_ = np.where(cross, v0 / np.where(cross, v0 - v1, 1.0), 0.0)
            pt = ci + np.array(o, np.float64); pt[:, ax] += t_
            pos += pt * cross[:, None]; cnt += cross
    verts = pos / np.maximum(cnt, 1)[:, None]
    tris = []
    for ax in range(3):
        b_, c_ = [a for a in range(3) if a != ax]
        e = np.zeros(3, int); e[ax] = 1
        # grid edges p -> p+e, away from the border in the other two directions
        lo = [0, 0, 0]; lo[b_] = 1; lo[c_] = 1
        hi = [D - 1, H - 1, W - 1]; hi[ax] -= 0
        rng = tuple(slice(lo[a], (vol.shape[a] - 1) if a != ax else (vol.shape[a] - 1)) for a in range(3))
        a0 = ins[rng]
        a1 = ins[tuple(slice(r.start + e[a], r.stop + e[a]) for a, r in enumerate(rng))]
        pi = np.argwhere(a0 != a1) + np.array([r.start for r in rng])
        eb = np.zeros(3, int); eb[b_] = 1
        ec = np.zeros(3, int); ec[c_] = 1
        q = [cid[tuple((pi - d).T)] for d in (eb + ec, ec, np.zeros(3, int), eb)]
        ok = (q[0] >= 0) & (q[1] >= 0) & (q[2] >= 0) & (q[3] >= 0)
        q = np.stack([x[ok] for x in q], 1)
        flip = ~(ins[tuple(pi[ok].T)] ^ (ax == 1))
        q[flip] = q[flip][:, ::-1]
        tris += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    return verts, np.concatenate(tris)


def largest_piece(verts, faces):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    n = len(verts)
    A = sp.coo_matrix((np.ones(len(faces) * 3), (faces.ravel(), faces[:, [1, 2, 0]].ravel())), (n, n))
    _, lab = connected_components(A, directed=False)
    keep = lab == np.argmax(np.bincount(lab[faces[:, 0]]))
    loc = -np.ones(n, np.int64); loc[keep] = np.arange(keep.sum())
    return verts[keep], loc[faces[keep[faces].all(1)]]


def head_motion(out, log=print, dense=True):
    """Each frame's pose and how the face has moved in it, from the skull-and-jaw solve when there is
    one (head/jaw.npz), else from the first solve: a dict with R, t (per frame), err (mm per frame),
    verts (the mesh at rest), pats (rank,n,3) and e (N,rank), and for the jaw omega (n,; None without
    a jaw), pivot, rot, slide; move(i) gives the mesh's movement in frame i, (n,3)."""
    z = np.load(out / "solve.npz"); m = np.load(out / "mesh.npz")
    if (out / "jaw.npz").exists():
        j = np.load(out / "jaw.npz")
        mo = dict(R=j["R"], t=j["t"], err=j["frame_error"], verts=j["v_verts"], pats=j["v_patterns"], e=j["e"],
                  omega=j["v_omega"], pivot=j["pivot"], rot=j["rot"], slide=j["slide"])
    else:
        mo = dict(R=z["R"], t=z["t"], err=z["frame_error"], verts=m["verts"], pats=m["patterns"], e=z["e"], omega=None)

    if dense and mo["omega"] is not None and (out / "dense.npz").exists():   # the frames set by dense matches (scan3d.dense)
        dn = np.load(out / "dense.npz")
        mo.update(R=dn["R"], t=dn["t"], e=dn["e"], rot=dn["rot"], slide=dn["slide"])

    def move(i):
        d = np.tensordot(mo["e"][i], mo["pats"], axes=(0, 0)) if len(mo["pats"]) else np.zeros_like(mo["verts"])
        if mo["omega"] is not None:
            V = torch.tensor(mo["verts"])
            jm = jaw_move(V, torch.tensor(mo["pivot"]), torch.tensor(mo["rot"][i:i + 1]), torch.tensor(mo["slide"][i:i + 1]))[0].numpy()
            d = d + mo["omega"][:, None] * (jm - mo["verts"])
        return d
    mo["move"] = move
    return mo


def fuse_head(subject: Path, log=print):
    """The head as the frames show it, with no generic head in it: head/fused.npz.

    Each frame's normal map becomes a depth map of the head as that frame sees it. With the solved pose
    and expression of each frame, all the depth maps are laid into one block of space around the head at
    rest; where they agree is the surface. A frame's depth map floats (its offset and tilt are loose): it
    is set against the landmark mesh first, then against the fused surface itself."""
    import torch.nn.functional as F
    from scipy.spatial import cKDTree
    out = head_dir(subject)
    rows = load_frames(subject)
    z = np.load(out / "solve.npz"); m = np.load(out / "mesh.npz")
    nf = np.load(out / "normals.npz"); nz, Mn = nf["normal"], nf["M"]
    mk = np.load(out / "masks.npz"); seg, Mseg = mk["seg"], mk["M"]
    skin = np.array([CLASSES.index(c) for c in SKIN_CLASSES])
    mo = head_motion(out)
    err = np.nan_to_num(mo["err"], nan=99.0)
    frames = [i for i in range(len(rows)) if err[i] <= FRAME_ERR_MAX]
    S = nz.shape[1]
    dev = "cuda"
    t0 = time.time()
    # 1. a depth map per frame
    cache = out / "depths.npz"
    newest = max((out / n_).stat().st_mtime for n_ in ("normals.npz", "jaw.npz", "mesh.npz", "dense.npz") if (out / n_).exists())
    if cache.exists() and cache.stat().st_mtime > newest:
        dz_ = np.load(cache); depth, dmask = dz_["depth"], dz_["mask"]
    else:
        depth = np.zeros((len(rows), S, S), np.float16); dmask = np.zeros((len(rows), S, S), bool)
        for i in frames:
            R, t = mo["R"][i], mo["t"][i]
            f_, cx, cy = float(z["f"][i]), float(z["cxy"][i, 0]), float(z["cxy"][i, 1])
            s_px = f_ / float(t[2]) * float(Mn[i][0, 0])
            # the landmark mesh in this frame's pose and expression, as a depth map on the normal map's grid
            Vc = (mo["verts"] + mo["move"](i)) @ R.T + t
            vp = np.stack([f_ * Vc[:, 0] / Vc[:, 2] + cx, f_ * Vc[:, 1] / Vc[:, 2] + cy], 1) @ Mn[i][:, :2].T + Mn[i][:, 2]
            skin_f = m["faces"][~m["eye"][m["faces"]].any(1)]
            _, _, prior = raster_fast(vp, (Vc[:, 2] - t[2]) * s_px, skin_f, (S, S))
            T_ = np.vstack([Mn[i], [0, 0, 1]]) @ np.linalg.inv(np.vstack([Mseg[i], [0, 0, 1]]))
            m_ = cv2.warpAffine(np.isin(seg[i], skin).astype(np.uint8), T_[:2].astype(np.float32), (S, S), flags=cv2.INTER_NEAREST)
            m_ = cv2.erode(m_, np.ones((5, 5), np.uint8)) > 0
            if m_.sum() < 5000:
                continue
            d_, m_ = integrate_normals(nz[i].astype(np.float32) / 127, m_, prior=prior)
            depth[i], dmask[i] = d_, m_
        np.savez_compressed(cache, depth=depth, mask=dmask)
        log(f"head fusion: a depth map for each of {int(dmask.any((1, 2)).sum())} frames, {time.time() - t0:.0f}s")
    frames = [i for i in frames if dmask[i].any()]
    import os
    top = int(os.environ.get("SCAN3D_FUSE_TOP", "0"))                      # an experiment: only the best frames
    if top:
        score = {i: float(rows[i]["sharp"]) * (float(z["f"][i]) / float(mo["t"][i][2])) ** 2 / max(err[i], 0.3) for i in frames}
        frames = sorted(frames, key=lambda i: -score[i])[:top]
    # 2. the block of space, and how the face's movement carries through it
    verts, pats = mo["verts"], mo["pats"]
    lo = verts.min(0) - np.array([0.035, 0.0, 0.035]); hi = verts.max(0) + np.array([0.035, 0.045, 0.035])
    dims = np.ceil((hi - lo) / VOXEL).astype(int) + 1
    hi = lo + (dims - 1) * VOXEL
    cd = np.maximum(dims // 4, 2)
    cg = np.stack(np.meshgrid(*[np.linspace(lo[a], hi[a], cd[a]) for a in range(3)], indexing="ij"), -1)
    dist, nn = cKDTree(verts).query(cg.reshape(-1, 3))
    fall = np.exp(-(dist / FIELD_REACH) ** 2)
    Bc = torch.tensor((pats[:, nn] * fall[None, :, None]).reshape(len(pats), *cd, 3), dtype=torch.float32, device=dev)   # (rank,d,h,w,3)
    jaw = mo["omega"] is not None
    if jaw:                                                                # each point's share of the jaw, on the same coarse grid
        Oc = torch.tensor((mo["omega"][nn] * fall).reshape(1, 1, *cd), dtype=torch.float32, device=dev)
        piv_t = torch.tensor(mo["pivot"], dtype=torch.float32, device=dev)
    lo_t = torch.tensor(lo, dtype=torch.float32, device=dev); span = torch.tensor(hi - lo, dtype=torch.float32, device=dev)
    ax = [torch.arange(int(dims[a]), device=dev, dtype=torch.float32) * VOXEL + float(lo[a]) for a in range(3)]
    log(f"head fusion: {dims[0]}x{dims[1]}x{dims[2]} voxels of {VOXEL * 1000:.2f} mm, {len(frames)} frames")

    def field(i, pts):
        """How far the points (N,3; head at rest) are moved by frame i's expression."""
        g = ((pts - lo_t) / span * 2 - 1)[:, [2, 1, 0]].view(1, -1, 1, 1, 3)
        mv = torch.zeros_like(pts)
        if len(Bc):
            fl = torch.einsum("r,rdhwc->cdhw", torch.tensor(mo["e"][i], dtype=torch.float32, device=dev), Bc)[None]
            mv = F.grid_sample(fl, g, mode="bilinear", align_corners=True, padding_mode="border").view(3, -1).T
        if jaw:                                                            # the jaw: a rigid turn about its joint, by each point's share
            om = F.grid_sample(Oc, g, mode="bilinear", align_corners=True, padding_mode="border").view(-1, 1)
            jm = jaw_move(pts, piv_t, torch.tensor(mo["rot"][i:i + 1], dtype=torch.float32, device=dev),
                          torch.tensor(mo["slide"][i:i + 1], dtype=torch.float32, device=dev))[0]
            mv = mv + om * (jm - pts)
        return mv

    def look(i, pts, coef):
        """Frame i's word on the points (N,3, at rest): signed distance in front of the surface it sees
        (m), a weight for how squarely it sees it, and how far the expression moved the point."""
        mv = field(i, pts)
        R = torch.tensor(mo["R"][i], dtype=torch.float32, device=dev); t = torch.tensor(mo["t"][i], dtype=torch.float32, device=dev)
        Pc = (pts + mv) @ R.T + t
        f_, cx, cy = float(z["f"][i]), float(z["cxy"][i, 0]), float(z["cxy"][i, 1])
        u = f_ * Pc[:, 0] / Pc[:, 2] + cx; v = f_ * Pc[:, 1] / Pc[:, 2] + cy
        Mi = Mn[i]
        su = float(Mi[0, 0]) * u + float(Mi[0, 1]) * v + float(Mi[0, 2]); sv = float(Mi[1, 0]) * u + float(Mi[1, 1]) * v + float(Mi[1, 2])
        g = torch.stack([(su + 0.5) / S * 2 - 1, (sv + 0.5) / S * 2 - 1], -1).view(1, -1, 1, 2)
        maps = torch.cat([torch.tensor(depth[i].astype(np.float32), device=dev)[None], torch.tensor(dmask[i], dtype=torch.float32, device=dev)[None],
                          torch.tensor(nz[i][..., 2].astype(np.float32) / 127, device=dev)[None]])[None]
        smp = F.grid_sample(maps, g, mode="bilinear", align_corners=False, padding_mode="zeros").view(3, -1)
        s_px = f_ / float(t[2]) * float(Mi[0, 0])
        Zs = smp[0] / s_px - (coef[0] + coef[1] * su + coef[2] * sv)
        sdf = Zs - (Pc[:, 2] - t[2])
        w = (smp[1] > 0.999) * torch.clamp(-smp[2], 0, 1)
        return sdf, w, mv.norm(dim=1), su, sv

    def calibrate(pts, nrm):
        """Each frame's depth offset and tilt, against points known to lie on the surface."""
        P = torch.tensor(pts, dtype=torch.float32, device=dev); Nr = torch.tensor(nrm, dtype=torch.float32, device=dev)
        coefs, miss = {}, []
        for i in frames:
            sdf, w, mv, su, sv = look(i, P, (0.0, 0.0, 0.0))
            facing = -(Nr @ torch.tensor(mo["R"][i], dtype=torch.float32, device=dev).T)[:, 2]
            ok = (w > 0) & (facing > 0.4) & (sdf.abs() < 0.03)
            if int(ok.sum()) < 300:
                continue
            A_ = torch.stack([torch.ones_like(su), su, sv], 1)[ok].double(); y = sdf[ok].double()
            wt = torch.ones_like(y)
            for _ in range(4):
                co = torch.linalg.lstsq(A_ * wt[:, None], (y * wt)[:, None]).solution[:, 0]
                res = y - A_ @ co
                wt = 1.0 / torch.sqrt(1.0 + (res / 0.002) ** 2)
            coefs[i] = tuple(float(c) for c in co)
            miss.append(float(res.abs().median()) * 1000)
        return coefs, miss

    vn0 = vertex_normals(verts, m["faces"])
    keepv = ~m["eye"]
    px = {i: float(z["f"][i]) / float(mo["t"][i][2]) for i in frames}                 # frame pixels per metre
    pm = float(np.median(list(px.values())))
    sh = {i: float(rows[i]["sharp"]) for i in frames}
    sm_ = float(np.median(list(sh.values())))
    big = {i: min(px[i] / pm, 2.5) * float(np.clip((sh[i] / sm_) ** 0.25, 0.7, 1.4)) for i in frames}   # how large and sharp the frame shows the head
    coefs, miss = calibrate(verts[keepv], vn0[keepv])
    log(f"head fusion: depth maps set against the landmark mesh: they lie {np.median(miss):.2f} mm from it at the median frame (worst tenth: {np.percentile(miss, 90):.2f} mm)")
    prev = None
    for rnd in range(FUSE_ROUNDS):
        # each part of the head from the frames that show it best: first, how good the best one is there
        best = torch.zeros(tuple(int(d) for d in dims), device=dev)
        for i in coefs:
            for x0 in range(0, int(dims[0]), 32):
                xs = ax[0][x0:x0 + 32]
                P = torch.stack(torch.meshgrid(xs, ax[1], ax[2], indexing="ij"), -1).view(-1, 3)
                sdf, w, mv, _, _ = look(i, P, coefs[i])
                q = w * big[i] * (sdf.abs() < TRUNC) / (1.0 + (mv / 0.004) ** 2)
                if prev is not None:
                    pv = prev[x0:x0 + 32].reshape(-1)
                    q = q * torch.where(torch.isfinite(pv), torch.exp(-(((torch.clamp(sdf / TRUNC, -1, 1) - pv) * TRUNC) / FUSE_ODD) ** 2), torch.ones_like(q))
                b_ = best[x0:x0 + 32]
                b_.copy_(torch.maximum(b_, q.view(b_.shape)))
        # smoothed, so that neighbouring voxels take the same frames
        best = F.max_pool3d(best[None, None], 5, 1, 2)[0, 0]
        acc = torch.zeros(tuple(int(d) for d in dims), device=dev); wsum = torch.zeros_like(acc)
        acc_s = torch.zeros_like(acc); wsum_s = torch.zeros_like(acc)     # the same from the best frames only
        for i in coefs:
            for x0 in range(0, int(dims[0]), 32):                         # in slabs, to fit the graphics card
                xs = ax[0][x0:x0 + 32]
                P = torch.stack(torch.meshgrid(xs, ax[1], ax[2], indexing="ij"), -1).view(-1, 3)
                sdf, w, mv, _, _ = look(i, P, coefs[i])
                q = w * big[i] / (1.0 + (mv / 0.004) ** 2)
                w_s = (q / best[x0:x0 + 32].reshape(-1).clamp(min=1e-6)).clamp(max=1) ** SELECT_P * q * (sdf > -TRUNC)
                w = w * q * (sdf > -TRUNC)
                tv = torch.clamp(sdf / TRUNC, -1, 1)
                if prev is not None:
                    pv = prev[x0:x0 + 32].reshape(-1)
                    odd = torch.where(torch.isfinite(pv), torch.exp(-(((tv - pv) * TRUNC) / FUSE_ODD) ** 2), torch.ones_like(tv))
                    w, w_s = w * odd, w_s * odd
                sh = (len(xs), int(dims[1]), int(dims[2]))
                acc[x0:x0 + 32] += (w * tv).view(sh); wsum[x0:x0 + 32] += w.view(sh)
                acc_s[x0:x0 + 32] += (w_s * tv).view(sh); wsum_s[x0:x0 + 32] += w_s.view(sh)
        known = wsum >= FUSE_MIN
        vol = torch.where(known, acc / wsum.clamp(min=1e-6), torch.full_like(acc, float("nan")))
        prev = vol
        # the shape in the large from all frames (they differ by a millimetre or so, each as a whole);
        # the shape finer than a few millimetres from the frames that show each part best
        g1 = torch.exp(-0.5 * (torch.arange(-7, 8, device=dev, dtype=torch.float32) / DETAIL_SIGMA) ** 2); g1 /= g1.sum()

        def low(x, mask):
            a, b_ = (torch.nan_to_num(x) * mask)[None, None], mask.float()[None, None]
            for d_ in range(3):
                shp = [1, 1, 1, 1, 1]; shp[2 + d_] = -1
                pad = [0, 0, 0]; pad[d_] = 7
                a, b_ = F.conv3d(a, g1.view(shp), padding=pad), F.conv3d(b_, g1.view(shp), padding=pad)
            return (a / b_.clamp(min=1e-6))[0, 0]
        ks = known & (wsum_s > 1e-3)
        vs = acc_s / wsum_s.clamp(min=1e-6)
        fine = torch.where(ks, vs - low(vs, ks), torch.nan_to_num(vol) - low(vol, known))
        vol = torch.where(known, low(vol, known) + fine, vol)
        # a little smoothing over known voxels, then the surface
        kf = known.float()[None, None]
        k1 = torch.tensor([0.25, 0.5, 0.25], device=dev)
        k3 = (k1[:, None, None] * k1[None, :, None] * k1[None, None, :])[None, None]
        sm = F.conv3d(torch.nan_to_num(vol)[None, None] * kf, k3, padding=1) / F.conv3d(kf, k3, padding=1).clamp(min=1e-6)
        v_, f_ = surface_nets((sm[0, 0] if rnd + 1 < FUSE_ROUNDS else torch.nan_to_num(vol)).cpu().numpy(), known.cpu().numpy())
        del sm, vs, fine
        v_, f_ = largest_piece(v_, f_)
        fv = v_ * VOXEL + lo
        fn = vertex_normals(fv, f_)
        log(f"head fusion: round {rnd + 1}: surface of {len(fv)} vertices, {len(f_)} triangles; {time.time() - t0:.0f}s")
        if rnd + 1 < FUSE_ROUNDS:
            sel = np.random.default_rng(0).choice(len(fv), min(len(fv), 60000), replace=False)
            coefs, miss = calibrate(fv[sel], fn[sel])
            log(f"head fusion: depth maps set against the fused surface: {np.median(miss):.2f} mm from it at the median frame (worst tenth: {np.percentile(miss, 90):.2f} mm)")
    # 3. a colour per vertex: the median of the frames that see it squarely (a first look, not the texture)
    P = torch.tensor(fv, dtype=torch.float32, device=dev); Nr = torch.tensor(fn, dtype=torch.float32, device=dev)
    cols = np.zeros((len(coefs), len(fv), 3), np.uint8); seen = np.zeros((len(coefs), len(fv)), bool)
    qv = np.zeros((len(coefs), len(fv)), np.float32)
    for j, i in enumerate(coefs):
        r = rows[i]
        sdf, w, mv, su, sv = look(i, P, coefs[i])
        facing = -(Nr @ torch.tensor(mo["R"][i], dtype=torch.float32, device=dev).T)[:, 2]
        ok = (w > 0) & (facing > 0.5) & (sdf.abs() < 0.003) & (mv < 0.004)
        qv[j] = (facing * big[i] * ok).cpu().numpy()
        img = cv2.imread(str(out / "crops" / str(r["crop"])))
        Mi = np.vstack([Mn[i], [0, 0, 1]]); inv = np.linalg.inv(Mi)
        su_, sv_ = su.cpu().numpy(), sv.cpu().numpy()
        u = inv[0, 0] * su_ + inv[0, 1] * sv_ + inv[0, 2] - r["x0"]; v = inv[1, 0] * su_ + inv[1, 1] * sv_ + inv[1, 2] - r["y0"]
        inb = (u >= 0) & (v >= 0) & (u < img.shape[1] - 1.01) & (v < img.shape[0] - 1.01)
        okn = ok.cpu().numpy() & inb
        cols[j][okn] = sample(img, u[okn], v[okn]); seen[j] = okn
    seen &= qv >= 0.6 * qv.max(0, keepdims=True)                           # only the frames that show the vertex about as well as the best
    colour = np.full((len(fv), 3), 128, np.uint8)
    for a in range(0, len(fv), 20000):
        x = np.where(seen[:, a:a + 20000, None], cols[:, a:a + 20000].astype(np.float32), np.nan)
        with np.errstate(all="ignore"):
            colour[a:a + 20000] = np.nan_to_num(np.nanmedian(x, 0), nan=128).astype(np.uint8)
    np.savez_compressed(out / "fused.npz", verts=fv.astype(np.float32), faces=f_.astype(np.int32), colour=colour, n_seen=seen.sum(0).astype(np.int16))
    log(f"head fusion: {out / 'fused.npz'}; a vertex is coloured from {int(np.median(seen.sum(0)))} frames at the median; {time.time() - t0:.0f}s")
    return fv, f_


# ------------------------------------------------------------------ texture
BASE_SIGMA = 16.0      # texels: colour coarser than this is blended over many frames, finer is selected
FINE = (1.0, 4.0)      # texels: the band of detail (about 0.3 to 1.2 mm) by which a frame's sharpness is judged
SHARP_SIGMA = 8.0      # texels over which that sharpness is measured
POWER = 10.0           # detail weights are raised to this: close to taking the best frame, without hard seams
FRAME_ERR_MAX = 2.0    # mm: frames whose landmarks miss by more than this are left out
DEPTH_TOL = 0.008      # m: a point further than this behind the drawn head is hidden
EXPR_TOL = 1.5         # mm: where the face has moved this far from the face at rest, a frame counts half
CALM_WIN = 41          # texels (about 11 mm): "where" in that rule means anywhere within this window
ODD = 0.08             # a frame's detail this far (log colour) from what the frames agree on counts for little
FALLBACK = 1e-4        # weight of what the frames agree on against a frame of usual quality
FLOW_SIGMA = 12.0      # half-size texels (7 mm): frames are shifted along the surface only this smoothly
FLOW_MAX = 8.0         # half-size texels (4.6 mm): and at most this far
FLOW_ROUNDS = 0        # off: on the mesh fitted to landmarks only it followed noise (3 mm shifts, no sharper median)
FLOW_BANDS = ((6.0, 24.0), (3.0, 12.0), (1.5, 6.0), (1.0, 4.0))   # half-size texels: what is matched in each round
SELECT_SIGMA = 32.0    # texels (about 9 mm): a frame's quality is smoothed over this, so that it wins whole patches
MAX_SOURCES = 24       # at most this many frames give detail
EPS = 4 / 255          # added before taking logs of colour


def _coarse(lg, m):
    """A picture's colour coarser than BASE_SIGMA, at a quarter of the size, ignoring texels outside m.
    -> (h/4, w/4, 3) and how much of each neighbourhood was inside m."""
    q = (TEX_W // 4, TEX_H // 4)
    num = cv2.GaussianBlur(cv2.resize(lg * m[..., None], q, interpolation=cv2.INTER_AREA), (0, 0), BASE_SIGMA / 4)
    den = cv2.GaussianBlur(cv2.resize(m, q, interpolation=cv2.INTER_AREA), (0, 0), BASE_SIGMA / 4)
    return num / np.maximum(den[..., None], 1e-4), den


def _fine(lum):
    """How much fine detail a picture has around each texel."""
    band = cv2.GaussianBlur(lum, (0, 0), FINE[0]) - cv2.GaussianBlur(lum, (0, 0), FINE[1])
    return cv2.GaussianBlur(np.abs(band), (0, 0), SHARP_SIGMA)


class Views:
    """Each picked frame as seen from the head's surface: colour, and how much to trust it, per texel."""

    def __init__(self, subject: Path, log=print, relief=True):
        out = head_dir(subject)
        self.out = out
        self.rows = load_frames(subject)
        self.z = np.load(out / "solve.npz")
        self.m = np.load(out / "mesh.npz")
        mk = np.load(out / "masks.npz")
        self.seg, self.Mseg = mk["seg"], mk["M"]
        self.head_ids = np.array([CLASSES.index(c) for c in SKIN_CLASSES])
        self.verts, self.faces = self.m["verts"], self.m["faces"]
        self.fid, self.bary, self.cyl = unroll(self.verts, self.faces)
        P, self.ok = surface_points(self.verts, self.faces, self.fid, self.bary)
        self.P = P.astype(np.float32)
        N_, _ = surface_points(vertex_normals(self.verts, self.faces), self.faces, self.fid, self.bary)
        self.Nrm = (N_ / np.maximum(np.linalg.norm(N_, axis=-1, keepdims=True), 1e-9)).astype(np.float32)
        self.relief = None
        if relief and (out / "relief.npz").exists():           # the skin's true distance from the mesh, texel by texel
            self.relief = cv2.resize(np.load(out / "relief.npz")["relief"], (TEX_W, TEX_H), interpolation=cv2.INTER_CUBIC)
            self.P = self.P + self.relief[..., None] * self.Nrm
        # per texel: how each movement pattern shifts it (relative to the face at rest)
        self.vpat = self.m["patterns"].astype(np.float32)                              # (rank, n, 3)
        self.pat = np.stack([surface_points(p_, self.faces, self.fid, self.bary)[0].astype(np.float32) for p_ in self.vpat])
        err = np.nan_to_num(self.z["frame_error"], nan=99.0)
        self.frames = [i for i in range(len(self.rows)) if err[i] <= FRAME_ERR_MAX]
        self.cache = {}
        self.flow = {}                 # per frame: a small shift along the surface (texels), at an eighth of the map's size
        self.gx, self.gy = np.meshgrid(np.arange(TEX_W, dtype=np.float32), np.arange(TEX_H, dtype=np.float32))
        log(f"head texture: {len(self.frames)} of {len(self.rows)} frames fit to {FRAME_ERR_MAX} mm or better; "
            f"{100 * self.ok.mean():.0f}% of the map is head surface")

    def posed(self, i):
        """The head's vertices in frame i's camera, the face moved as in that frame; and the camera
        (focal length, centre in the frame's saved crop)."""
        r, z = self.rows[i], self.z
        dv = self.verts + np.tensordot(z["e"][i], self.vpat, axes=(0, 0))
        return dv @ z["R"][i].T + z["t"][i], float(z["f"][i]), float(z["cxy"][i, 0] - r["x0"]), float(z["cxy"][i, 1] - r["y0"])

    def view(self, i):
        """-> colour (TEX_H,TEX_W,3 float32, 0-1); how well the frame sees each texel (0-1: in view, not
        hidden, on the head, facing the camera); and that times how close the face is to rest there.
        Worked out once per frame, then kept."""
        if i not in self.cache:
            self.cache[i] = self._view(i)
        y0, y1, x0, x1, c8, g8, w8 = self.cache[i]
        col, geo, w = np.zeros((TEX_H, TEX_W, 3), np.float32), np.zeros((TEX_H, TEX_W), np.float32), np.zeros((TEX_H, TEX_W), np.float32)
        col[y0:y1, x0:x1] = c8.astype(np.float32) / 255
        geo[y0:y1, x0:x1] = g8.astype(np.float32) / 255
        w[y0:y1, x0:x1] = w8.astype(np.float32) / 255
        return col, geo, w

    def _view(self, i):
        r, z = self.rows[i], self.z
        img = cv2.imread(str(self.out / "crops" / str(r["crop"])))
        shift = np.tensordot(z["e"][i].astype(np.float32), self.pat, axes=(0, 0))        # (H,W,3) m
        R, t = z["R"][i].astype(np.float32), z["t"][i].astype(np.float32)
        P, Nrm, ok = self.P, self.Nrm, self.ok
        if i in self.flow:             # this texel shows the surface a little to the side of where the mesh has it
            fl = cv2.resize(self.flow[i].astype(np.float32), (TEX_W, TEX_H), interpolation=cv2.INTER_CUBIC)
            mx, my = self.gx + fl[..., 0], self.gy + fl[..., 1]
            rm = lambda a, how=cv2.INTER_LINEAR: cv2.remap(a, mx, my, how, borderMode=cv2.BORDER_REPLICATE)
            P, Nrm, shift = rm(P), rm(Nrm), rm(shift)
            ok = ok & (rm(ok.astype(np.uint8), cv2.INTER_NEAREST) > 0)
        Pc = (P + shift) @ R.T + t
        Vc, f, cx, cy = self.posed(i)
        u = f * Pc[..., 0] / Pc[..., 2] + cx
        v = f * Pc[..., 1] / Pc[..., 2] + cy
        col = cv2.remap(img, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        inside = (u >= 1) & (v >= 1) & (u < img.shape[1] - 2) & (v < img.shape[0] - 2)
        # facing the camera
        facing = np.clip(-((Nrm @ R.T) * Pc).sum(-1) / np.maximum(np.linalg.norm(Pc, axis=-1), 1e-9), 0, 1)
        # not hidden by another part of the head: a depth picture of the head in this frame, at a third of the size
        sc = 1 / 3
        xy = np.stack([(f * Vc[:, 0] / Vc[:, 2] + cx) * sc, (f * Vc[:, 1] / Vc[:, 2] + cy) * sc], 1)
        zb = depth_picture(xy, Vc[:, 2], self.faces, (int(img.shape[0] * sc) + 1, int(img.shape[1] * sc) + 1))
        zs = cv2.remap(zb, u * sc, v * sc, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1e9)
        # next to a step in depth (the nose in front of a cheek, the head's outline) a small error in shape
        # puts the wrong thing on the surface: leave a margin
        k5 = np.ones((5, 5), np.uint8)
        step = ((cv2.dilate(zb, k5) - cv2.erode(zb, k5)) > 0.01).astype(np.uint8)
        seen = (Pc[..., 2] < zs + DEPTH_TOL) & (cv2.remap(step, u * sc, v * sc, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1) == 0)
        # the head itself, not something in front of it
        Ms = self.Mseg[i]
        su = Ms[0, 0] * (u + r["x0"]) + Ms[0, 1] * (v + r["y0"]) + Ms[0, 2]
        sv = Ms[1, 0] * (u + r["x0"]) + Ms[1, 1] * (v + r["y0"]) + Ms[1, 2]
        lab = cv2.remap(self.seg[i], su.astype(np.float32), sv.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        head = cv2.erode(np.isin(lab, self.head_ids).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # keep off the outline
        # the face close to its shape at rest here and around here (skin creases next to a part that has
        # moved; an eyeball looks different when its lids have)
        moved = cv2.dilate(np.linalg.norm(shift, axis=-1) * 1000, np.ones((CALM_WIN, CALM_WIN), np.uint8))
        calm = 1.0 / (1.0 + (moved / EXPR_TOL) ** 2)
        geo = (ok & inside & seen & head) * np.clip((facing - 0.35) / 0.35, 0, 1)
        g8 = (np.clip(geo, 0, 1) * 255 + 0.5).astype(np.uint8)
        w8 = (np.clip(geo * calm, 0, 1) * 255 + 0.5).astype(np.uint8)
        ys, xs = np.where(g8 > 0)
        if len(ys) == 0:
            return 0, 0, 0, 0, np.zeros((0, 0, 3), np.uint8), np.zeros((0, 0), np.uint8), np.zeros((0, 0), np.uint8)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        return y0, y1, x0, x1, col[y0:y1, x0:x1].copy(), g8[y0:y1, x0:x1].copy(), w8[y0:y1, x0:x1].copy()


def _match_picture(L, valid, lo=1.0, hi=4.0):
    """A picture for matching: detail between lo and hi texels across, evened out so that light and
    contrast do not count, as 8 bits with grey where there is nothing."""
    band = (cv2.GaussianBlur(L, (0, 0), lo) - cv2.GaussianBlur(L, (0, 0), hi)) * valid
    s_ = np.sqrt(cv2.GaussianBlur(band * band, (0, 0), 2 * hi)) + 0.01
    return np.clip(128 + 50 * band / s_, 0, 255).astype(np.uint8)


def _shift(img, flow, how=cv2.INTER_LINEAR):
    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], how, borderMode=cv2.BORDER_REPLICATE)


def smooth_flow(f, c, sigma=None, most=None):
    """A flow made smooth, trusting it by c (0-1) and going to nothing where nothing is trusted; and capped."""
    sigma, most = sigma or FLOW_SIGMA, most or FLOW_MAX
    den = cv2.GaussianBlur(c, (0, 0), sigma)
    fs = cv2.GaussianBlur(f * c[..., None], (0, 0), sigma) / (den[..., None] + 0.02)
    mag = np.linalg.norm(fs, axis=-1, keepdims=True)
    return fs * np.minimum(1.0, most / np.maximum(mag, 1e-6))


def align_frames(V, coarse, log=print):
    """Line the frames up with each other on the surface (sets V.flow).

    The mesh and the poses put each frame on the map to a millimetre or two; between landmarks it can be
    off by more. The frames are compared, not pairwise (two frames differ in light and expression), but
    each with what all of them agree on: the median of their detail. Each frame is shifted smoothly to
    match it, the median is taken again, now sharper, and so on."""
    hs = (TEX_W // 2, TEX_H // 2)
    n = len(V.frames)
    L = np.zeros((n, hs[1], hs[0]), np.float16)
    Wc = np.zeros((n, hs[1], hs[0]), np.uint8)
    for j, i in enumerate(V.frames):
        col, geo, w = V.view(i)
        D = (np.log(col + EPS) - cv2.resize(coarse[i], (TEX_W, TEX_H), interpolation=cv2.INTER_LINEAR)).mean(-1) * (geo > 0.05)
        L[j] = cv2.resize(D, hs, interpolation=cv2.INTER_AREA)
        Wc[j] = (cv2.resize(w, hs, interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flows = np.zeros((n, hs[1], hs[0], 2), np.float16)
    A = np.zeros_like(L)
    fine = lambda x: np.abs(cv2.GaussianBlur(x, (0, 0), 0.5) - cv2.GaussianBlur(x, (0, 0), 2.0))
    own = None
    for rnd in range(FLOW_ROUNDS + 1):
        ok_ = np.zeros((n, hs[1], hs[0]), bool)
        for j in range(n):
            f = flows[j].astype(np.float32)
            A[j] = _shift(L[j].astype(np.float32), f)
            ok_[j] = _shift(Wc[j], f) > 76
        R = np.zeros((hs[1], hs[0]), np.float32)
        cover = ok_.sum(0)
        for r0 in range(0, hs[1], 16):
            x = np.where(ok_[:, r0:r0 + 16], A[:, r0:r0 + 16].astype(np.float32), np.nan)
            with np.errstate(all="ignore"):
                R[r0:r0 + 16] = np.nan_to_num(np.nanmedian(x, 0))
        face = cover >= 0.6 * cover.max()                                 # where most frames see the surface: the face
        if own is None:                                                   # the frames' own fine detail, for scale
            own = np.zeros(R.shape, np.float32); cnt = np.zeros(R.shape, np.float32)
            for j in range(n):
                own += fine(L[j].astype(np.float32)) * ok_[j]; cnt += ok_[j]
            own = own / np.maximum(cnt, 1)
        keep = 100 * np.median((fine(R) / np.maximum(own, 1e-6))[face])
        mag = np.linalg.norm(flows.astype(np.float32), axis=-1)[ok_ & face[None]] * 0.57
        agree = np.mean([np.corrcoef(cv2.GaussianBlur(A[j].astype(np.float32), (0, 0), 1.5)[face & ok_[j]],
                                     cv2.GaussianBlur(R, (0, 0), 1.5)[face & ok_[j]])[0, 1] for j in range(0, n, 7) if (face & ok_[j]).sum() > 2000])
        log(f"head texture: lining up, round {rnd}: the median of the frames has {keep:.0f}% of a single frame's fine detail; "
            f"a frame's detail agrees with it {agree:.2f} (1: the same); frames shifted {np.median(mag):.2f} mm at the median, {np.percentile(mag, 95):.2f} mm (95%) on the face")
        if rnd == FLOW_ROUNDS:
            break
        lo, hi = FLOW_BANDS[min(rnd, len(FLOW_BANDS) - 1)]                # large features first, then finer ones
        Rm = _match_picture(R, (cover >= 5).astype(np.float32), lo, hi)
        tex = cv2.GaussianBlur(np.abs(Rm.astype(np.float32) - 128), (0, 0), hi)
        tex = np.clip(tex / max(float(np.median(tex[face])), 1e-6), 0, 1) * (cover >= 5)
        better = 0
        for j in range(n):
            Fm = _match_picture(L[j].astype(np.float32), (Wc[j] > 12).astype(np.float32), lo, hi)
            f0 = flows[j].astype(np.float32)
            f = dis.calc(Rm, Fm, f0.copy())
            c = (_shift(Wc[j], f).astype(np.float32) / 255) * tex
            fs = smooth_flow(f, c, sigma=max(FLOW_SIGMA, 3 * hi))
            # keep it only if the frame then matches better
            m = (ok_[j] & (cover >= 5))
            if m.sum() < 500:
                continue
            e0 = np.abs(_shift(Fm, f0).astype(np.float32) - Rm)[m].mean()
            e1 = np.abs(_shift(Fm, fs).astype(np.float32) - Rm)[m].mean()
            if e1 < e0:
                flows[j] = fs; better += 1
        log(f"head texture: lining up, round {rnd + 1}: {better} of {n} frames match better after their shift")
    for j, i in enumerate(V.frames):
        V.flow[i] = (cv2.resize(flows[j].astype(np.float32), (TEX_W // 8, TEX_H // 8), interpolation=cv2.INTER_AREA) * 2).astype(np.float16)
    V.cache.clear()
    return flows


def build_texture(subject: Path, log=print):
    """The head's colour map: head/texture.png, and texture_mean.png (the plain mean, for comparison).

    Coarse colour is the tone the frames share. Detail is not averaged: a few of the best frames each
    give whole patches of the surface (best: sees the patch squarely, has fine detail there, is lit like
    the others, and the face there is close to its shape at rest)."""
    V = Views(subject, log)
    out, ok = V.out, V.ok
    lowsz = (TEX_W // 8, TEX_H // 8)
    full = (TEX_W, TEX_H)
    t0 = time.time()
    # pass 1: each frame's coarse colour, to find the tone the frames share
    coarse, lows, lw = {}, [], []
    for j, i in enumerate(V.frames):
        col, geo, w = V.view(i)
        g, den = _coarse(np.log(col + EPS), (geo > 0.05).astype(np.float32))
        coarse[i] = g
        lows.append(cv2.resize(g, lowsz, interpolation=cv2.INTER_AREA))
        lw.append(cv2.resize(den, lowsz, interpolation=cv2.INTER_AREA))
        if (j + 1) % 100 == 0:
            log(f"head texture: {j + 1} of {len(V.frames)} frames laid on the head, {time.time() - t0:.0f}s")
    lows, lw = np.stack(lows), np.stack(lw)                               # (n,h,w,3), (n,h,w)
    off = np.zeros((len(lows), 3), np.float32)                            # each frame's light: a gain per channel
    for it in range(4):
        base = _weighted_median(lows - off[:, None, None], lw)
        d = lows - base[None]
        for j in range(len(lows)):
            m = lw[j] > 0.5
            if m.sum() > 50:
                off[j] = np.median(d[j][m], 0)
    off -= np.median(off, 0)                                              # the usual light is the reference
    base = _weighted_median(lows - off[:, None, None], lw)
    base_full = cv2.resize(base, full, interpolation=cv2.INTER_CUBIC)
    log(f"head texture: shared tone from {len(lows)} frames in {time.time() - t0:.0f}s; "
        f"light differs between frames by x{np.exp(np.percentile(np.abs(off), 90)):.2f} (top tenth)")

    if FLOW_ROUNDS:
        align_frames(V, coarse, log)
        log(f"head texture: frames lined up with each other, {time.time() - t0:.0f}s")
    Rc = [None]                                                           # what the lined-up frames agree on (set below)

    def detail(i, j):
        """A frame's detail (log colour minus its coarse colour), and how good it is at each texel:
        how well it sees the surface x how much fine detail it has, smoothed so it wins whole patches."""
        col, geo, w = V.view(i)
        valid = geo > 0.05
        D = (np.log(col + EPS) - cv2.resize(coarse[i], full, interpolation=cv2.INTER_LINEAR)) * valid[..., None]
        # the light on this frame here must look like the shared tone: a shadow or a stray object does not
        tone = cv2.resize(lows[j] - off[j], full, interpolation=cv2.INTER_LINEAR) - base_full
        alike = np.exp(-(np.abs(tone).mean(-1) / 0.25) ** 2)
        sharp = _fine(D.mean(-1))
        # and it must look like what the frames agree on, a few texels across: a highlight, a crease of
        # an expression or something in front of the face does not
        same = 1.0
        if Rc[0] is not None:
            dif = cv2.GaussianBlur(D - Rc[0], (0, 0), 2.0)
            same = np.exp(-(np.abs(dif).mean(-1) / ODD) ** 2)
        q = cv2.GaussianBlur((w + 0.01 * geo) * alike * sharp * same, (0, 0), SELECT_SIGMA) * valid
        return D, q * same, sharp, valid, col, w

    # pass 2a: what the lined-up frames agree on: the median of their detail, texel by texel (at half size)
    hs = (TEX_W // 2, TEX_H // 2)
    Dh = np.zeros((len(V.frames), hs[1], hs[0], 3), np.int8)
    Wh = np.zeros((len(V.frames), hs[1], hs[0]), bool)
    mean_num, mean_den = np.zeros((TEX_H, TEX_W, 3), np.float32), np.zeros((TEX_H, TEX_W), np.float32)
    for j, i in enumerate(V.frames):
        D, q, sharp, valid, col, w = detail(i, j)
        Dh[j] = np.clip(cv2.resize(D, hs, interpolation=cv2.INTER_AREA) * 100, -127, 127).round()
        Wh[j] = cv2.resize(w, hs, interpolation=cv2.INTER_AREA) > 0.3
        mean_num += col * w[..., None]; mean_den += w
    med = np.zeros((hs[1], hs[0], 3), np.float32)
    cover = Wh.sum(0)
    for r0 in range(0, hs[1], 16):
        x = np.where(Wh[:, r0:r0 + 16, :, None], Dh[:, r0:r0 + 16].astype(np.float32), np.nan)
        with np.errstate(all="ignore"):
            med[r0:r0 + 16] = np.nan_to_num(np.nanmedian(x, 0)) / 100
    del Dh, Wh
    Rc[0] = cv2.resize(med, full, interpolation=cv2.INTER_CUBIC)
    agreed = cv2.resize((cover >= 3).astype(np.uint8), full, interpolation=cv2.INTER_NEAREST) > 0
    log(f"head texture: what the frames agree on, from a median of {int(np.median(cover[cover > 0]))} frames per texel, {time.time() - t0:.0f}s")
    # pass 2b: how good each frame is where
    ql = np.zeros((len(V.frames),) + lowsz[::-1], np.float32)
    for j, i in enumerate(V.frames):
        D, q, sharp, valid, col, w = detail(i, j)
        ql[j] = cv2.resize(q, lowsz, interpolation=cv2.INTER_AREA)
    ref = float(np.percentile(ql.max(0)[ql.max(0) > 0], 50))
    log(f"head texture: every frame scored in {time.time() - t0:.0f}s")

    # which frames to take: the one that adds most, then the one that adds most to that, and so on
    order, cur = [], np.zeros(lowsz[::-1], np.float32)
    for n in range(MAX_SOURCES):
        # more detail where there is some already, and any detail where there is none yet
        bare = 0.2 * (np.median(cur[cur > 0]) if n else 0.0) * ((ql > 0) & (cur[None] == 0)).sum((1, 2))
        gain = np.maximum(ql - cur[None], 0).sum((1, 2)) + bare
        j = int(np.argmax(gain))
        if n and gain[j] < 0.01 * cur.sum():
            break
        order.append(j)
        cur = np.maximum(cur, ql[j])

    # pass 3: lay them down. Each texel takes its detail from the frame that is best there (nearly: the
    # weights are a high power of the smoothed quality, so patches have soft edges)
    # Fine detail changes source abruptly; shading a few millimetres across changes over a wider band, so
    # that two patches lit differently do not meet at a visible line
    num, den = np.zeros((TEX_H, TEX_W, 3), np.float64), np.zeros((TEX_H, TEX_W), np.float64)
    num_m, den_m = np.zeros((TEX_H, TEX_W, 3), np.float64), np.zeros((TEX_H, TEX_W), np.float64)
    best_q, best_j = np.zeros((TEX_H, TEX_W), np.float32), -np.ones((TEX_H, TEX_W), np.int32)
    src_sharp = np.zeros((TEX_H, TEX_W), np.float32)
    used = []
    for n, j in enumerate(order):
        i = V.frames[j]
        D, q, sharp, valid, _, _ = detail(i, j)
        Dm = cv2.GaussianBlur(D, (0, 0), FINE[1])
        ww = (q / ref).astype(np.float64) ** POWER
        wm = (q / ref).astype(np.float64) ** (POWER / 3)
        num += (D - Dm) * ww[..., None]; den += ww
        num_m += Dm * wm[..., None]; den_m += wm
        up = q > best_q
        best_q[up], best_j[up], src_sharp[up] = q[up], j, sharp[up]
        used.append(j)
    for n, j in enumerate(used):
        log(f"head texture: {n + 1:2d}. frame {int(V.rows[V.frames[j]]['frame']):6d} gives {100 * (best_j == j).sum() / max(ok.sum(), 1):4.1f}% of the surface")
    # where no frame is good, what the frames agree on stands in
    Rm = cv2.GaussianBlur(Rc[0], (0, 0), FINE[1])
    num += (Rc[0] - Rm) * (FALLBACK * agreed)[..., None]; den += FALLBACK * agreed
    num_m += Rm * (FALLBACK ** (1 / 3) * agreed)[..., None]; den_m += FALLBACK ** (1 / 3) * agreed
    seen = (den > 0) & ok
    Dsel = (num / np.maximum(den, 1e-200)[..., None] + num_m / np.maximum(den_m, 1e-200)[..., None]).astype(np.float32)
    med_tex = np.exp(base_full + Rc[0]) - EPS
    tex = np.exp(base_full + Dsel * seen[..., None]) - EPS
    mean = mean_num / np.maximum(mean_den[..., None], 1e-9)
    for name, img, m in (("texture", tex, seen), ("texture_mean", mean, (mean_den > 0) & ok), ("texture_median", med_tex, agreed & ok)):
        im = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
        im[~m] = 128
        im[~ok] = 0
        cv2.imwrite(str(out / f"{name}.png"), im)
    # does the map keep the detail of the frames it was taken from, texel by texel?
    s_tex = _fine(np.log(np.clip(tex, 0, 1) + EPS).mean(-1))
    s_mean = _fine(np.log(np.clip(mean, 0, 1) + EPS).mean(-1))
    s_med = _fine(np.log(np.clip(med_tex, 0, 1) + EPS).mean(-1))
    m = seen & (src_sharp > 0) & (best_q > 0.3 * ref)
    kept, kept_mean, kept_med = np.median(s_tex[m] / src_sharp[m]), np.median(s_mean[m] / src_sharp[m]), np.median(s_med[m] / src_sharp[m])
    share = np.sort(np.bincount(best_j[seen & (best_j >= 0)], minlength=len(V.frames)))[::-1] / max(int(seen.sum()), 1)
    np.savez_compressed(out / "texture_info.npz", best=best_j, seen=seen, sources=np.array([V.frames[j] for j in used]),
                        kept=kept, kept_mean=kept_mean)
    log(f"head texture: {100 * seen.sum() / max(ok.sum(), 1):.0f}% of the head surface covered from {len(used)} frames (the 5 largest give "
        f"{100 * share[:5].sum():.0f}%)")
    log(f"head texture: the map has {100 * kept:.0f}% of the fine detail of the frames it was taken from; the plain mean of all frames has "
        f"{100 * kept_mean:.0f}%, the median of the lined-up frames {100 * kept_med:.0f}%; {time.time() - t0:.0f}s")
    return tex


def _weighted_median(x, w):
    """Median over the first axis of x (n,h,w,3), ignoring entries whose weight (n,h,w) is small."""
    m = w > 0.5
    y = np.where(m[..., None], x, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(y, 0)
    return np.nan_to_num(med, nan=float(np.log(0.5))).astype(np.float32)


# ------------------------------------------------------------------ pictures
def sample(tex, u, v):
    """The picture's colour at the points (u, v), between pixels: (M,3) uint8."""
    h, w = tex.shape[:2]
    u, v = np.clip(u, 0, w - 1.001), np.clip(v, 0, h - 1.001)
    x0, y0 = u.astype(int), v.astype(int)
    a, b = (u - x0)[:, None], (v - y0)[:, None]
    t = tex.astype(np.float32)
    out = (t[y0, x0] * (1 - a) + t[y0, x0 + 1] * a) * (1 - b) + (t[y0 + 1, x0] * (1 - a) + t[y0 + 1, x0 + 1] * a) * b
    return (out + 0.5).astype(np.uint8)


def draw_head(verts, faces, R, t, f, size, tex=None, cyl=None, shade=True, base=None):
    """The head from one camera. With a texture: its colour (looked up through the unrolled map, at
    `base`, the vertices before the relief moved them). Without: grey, lit from the camera's upper left.
    -> (size,size,3) uint8."""
    Vc = verts @ R.T + t
    xy = np.stack([f * Vc[:, 0] / Vc[:, 2] + size / 2, f * Vc[:, 1] / Vc[:, 2] + size / 2], 1)
    fid, bary, _ = (raster_fast if len(faces) > 30000 else raster)(xy, Vc[:, 2], faces, (size, size))
    ok = fid >= 0
    img = np.full((size, size, 3), 255, np.uint8)
    vn = vertex_normals(verts, faces) @ R.T
    n = (vn[faces[fid[ok]]] * bary[ok][..., None]).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    if tex is None:
        lit = np.clip(n @ -np.array([0.4, 0.4, 0.82]), 0, 1)       # from the side a little, so that relief shows
        img[ok] = (np.clip(0.2 + 0.8 * lit, 0, 1)[:, None] * np.array([200, 205, 215])).astype(np.uint8)
        return img
    P = ((verts if base is None else base)[faces[fid[ok]]] * bary[ok][..., None]).sum(1)
    ang = np.arctan2(P[:, 0] - cyl["c"][0], P[:, 2] - cyl["c"][1])
    u = ((ang / (2 * np.pi) + 0.5) * TEX_W).astype(np.float32)
    v = ((cyl["y1"] - P[:, 1]) / (cyl["y1"] - cyl["y0"]) * (TEX_H - 1)).astype(np.float32)
    img[ok] = sample(tex, u, v)
    return img


def _look(yaw, pitch, centre, dist):
    """Camera rotation and translation for a view from `yaw`/`pitch` degrees around the head (body: y up, z front)."""
    y, p = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    flip = np.diag([1.0, -1.0, -1.0])                 # body (y up, z towards the viewer) -> camera (y down, z away)
    R = flip @ Rx @ Ry
    return R, np.array([0, 0, dist]) - R @ centre


def pictures(subject: Path, log=print):
    """head/views.jpg (the head from five sides: generic shape, solved shape, with its texture) and
    head/compare.jpg (video frames next to the head drawn in the same pose)."""
    out = head_dir(subject)
    V = Views(subject, log)
    tex = cv2.imread(str(out / "texture.png"))
    mean = cv2.imread(str(out / "texture_mean.png"))
    m = dict(V.m)
    coarse_v, coarse_f = m["verts"], m["faces"]
    m["base"] = m["verts"]
    if (out / "mesh_dense.npz").exists():
        m = dict(np.load(out / "mesh_dense.npz"))
    c = m["verts"].mean(0) + np.array([0, 0.02, 0])
    size, f, dist = 560, 560 * 4.2, 1.1
    rowsimg = []
    for label, verts, fc, tx, bs in (("generic head", m["generic"], m["faces"], None, None), ("landmarks only", coarse_v, coarse_f, None, None),
                                     ("with the relief from every pixel", m["verts"], m["faces"], None, None),
                                     ("plain mean of the frames", m["verts"], m["faces"], mean, m["base"]), ("selection", m["verts"], m["faces"], tex, m["base"])):
        tiles = [draw_head(verts, fc, *_look(yaw, -5, c, dist), f, size, tx, V.cyl, base=bs) for yaw in (-70, -35, 0, 35, 70)]
        strip = np.concatenate(tiles, 1)
        cv2.putText(strip, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        rowsimg.append(strip)
    cv2.imwrite(str(out / "views.jpg"), np.concatenate(rowsimg, 0), [cv2.IMWRITE_JPEG_QUALITY, 92])
    # frames next to the head in their pose: the sharpest frames, spread over time
    z = V.z
    order = sorted(V.frames, key=lambda i: -float(V.rows[i]["sharp"]))[:60]
    pick = sorted(order[:: max(1, len(order) // 6)][:6])
    tiles = []
    for i in pick:
        r = V.rows[i]
        img = cv2.imread(str(out / "crops" / str(r["crop"])))
        de = z["e"][i]
        dv = m["verts"] + sum(float(de[k]) * m["patterns"][k] for k in range(len(de)))
        Vc = dv @ z["R"][i].T + z["t"][i]
        xy = np.stack([z["f"][i] * Vc[:, 0] / Vc[:, 2] + z["cxy"][i, 0] - r["x0"], z["f"][i] * Vc[:, 1] / Vc[:, 2] + z["cxy"][i, 1] - r["y0"]], 1)
        fid, bary, _ = (raster_fast if len(m["faces"]) > 30000 else raster)(xy, Vc[:, 2], m["faces"], img.shape[:2])
        ok = fid >= 0
        ren = img.copy() // 3 + 120
        P = (m["base"][m["faces"][fid[ok]]] * bary[ok][..., None]).sum(1)
        ang = np.arctan2(P[:, 0] - V.cyl["c"][0], P[:, 2] - V.cyl["c"][1])
        u = ((ang / (2 * np.pi) + 0.5) * TEX_W).astype(np.float32)
        v = ((V.cyl["y1"] - P[:, 1]) / (V.cyl["y1"] - V.cyl["y0"]) * (TEX_H - 1)).astype(np.float32)
        ren[ok] = sample(tex, u, v)
        # the same window around the face in both
        bx = np.load(out / "landmarks.npz")["box"][i]
        s2 = 1.7 * bx[2]
        x0, y0 = int(bx[0] - r["x0"] - s2 / 2), int(bx[1] - r["y0"] - s2 / 2)
        M = np.float32([[420 / s2, 0, -x0 * 420 / s2], [0, 420 / s2, -y0 * 420 / s2]])
        a, b = (cv2.warpAffine(x, M, (420, 420), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_CUBIC) for x in (img, ren))
        tiles.append(np.concatenate([a, b], 0))
    cv2.imwrite(str(out / "compare.jpg"), np.concatenate(tiles, 1), [cv2.IMWRITE_JPEG_QUALITY, 92])
    log(f"head pictures: {out / 'views.jpg'}, {out / 'compare.jpg'} (video above, the head drawn in the same pose below)")


# ------------------------------------------------------------------ cli
STEPS = {"frames": pick_frames, "landmarks": find_landmarks, "masks": find_masks, "solve": solve_head, "mesh": fit_mesh, "jaw": solve_jaw,
         "normals": find_normals, "fuse": fuse_head, "texture": build_texture, "pictures": pictures}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return
    from .paths import ROOT
    subject = ROOT / "subjects" / argv[0]
    steps = argv[1:] or list(STEPS)
    for s in steps:
        t0 = time.time()
        STEPS[s](subject)
        print(f"head: {s} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
