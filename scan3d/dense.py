"""Dense registration of the head: every frame set against a rendering of the head we have so far.

The landmark solves place each frame by a couple of hundred points. Here the head as fused so far (a
surface with a colour at every vertex) is drawn the way a frame should show it: that frame's pose, jaw
angle and face movement. Optical flow between the drawing and the frame says where every visible point
of the surface really is in the picture, and the frame's pose, jaw and movement are solved again from
those thousands of matches. Drawing and solving are repeated a few times.

    python -m scan3d.dense SUBJECT bench     # a made-up case with known answers: how well does it work?
    python -m scan3d.dense SUBJECT run       # the subject's frames -> head/dense.npz

The benchmark draws the fused head in the poses of real frames, under a different light each time,
blurred and with noise, and starts the registration from poses that are off by about as much as the
landmark solve's are. What it recovers is scored in millimetres against the poses that were drawn.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .head import (FIELD_REACH, head_dir, head_motion, jaw_move, load_frames, raster_fast, sample, vertex_normals)

ROUNDS = 3             # draw, match, solve: this many times per frame
MAX_POINTS = 6000      # matches used per frame
FB_MAX = 1.0           # px: a match is kept if flow there and back returns this close
FACING_MIN = 0.35      # the surface must face the camera at least this much (cosine)
SCALE_MM = 0.5         # a miss of this size starts to count as an outlier
FRAME_ERR_MAX = 2.0    # mm: frames the landmark solve fitted worse than this are not registered


def _aa(r):
    from .body_model import axis_angle_to_matrix
    return axis_angle_to_matrix(r)


class Head:
    """The head so far: vertices at rest, faces, a colour per vertex, and how each vertex moves."""

    def __init__(self, verts, faces, colour, mo):
        from scipy.spatial import cKDTree
        self.verts = np.asarray(verts, np.float64); self.faces = np.asarray(faces); self.colour = np.asarray(colour, np.float32)
        self.normals = vertex_normals(self.verts, self.faces)
        dist, nn = cKDTree(mo["verts"]).query(self.verts)
        fall = np.exp(-(dist / FIELD_REACH) ** 2)
        self.pat = torch.tensor(mo["pats"][:, nn] * fall[None, :, None])                       # (rank,n,3)
        self.om = torch.tensor(mo["omega"][nn] * fall) if mo.get("omega") is not None else None
        self.pivot = torch.tensor(mo["pivot"]) if self.om is not None else None
        self.P = torch.tensor(self.verts)
        self.valid = None

    def painted_by(self, par, f, cxy, frame_bgr, origin):
        """This head with the colours of one real frame, on the vertices that frame sees squarely: a
        copy. A real photograph carried by the geometry matches another photograph far better than
        colours averaged from many lights."""
        import copy
        with torch.no_grad():
            Vc = self.posed(par).numpy()
        xy = project(Vc, f, cxy) - np.array(origin)
        h, w = frame_bgr.shape[:2]
        fid, _, _ = raster_fast(xy, Vc[:, 2], self.faces, (h, w))
        seen = np.zeros(len(self.verts), bool); seen[np.unique(self.faces[fid[fid >= 0]])] = True
        R = (par["R0"] @ _aa(par["drot"][None])[0]).numpy()
        seen &= -(self.normals @ R.T)[:, 2] > FACING_MIN
        seen &= (xy[:, 0] > 1) & (xy[:, 0] < w - 2) & (xy[:, 1] > 1) & (xy[:, 1] < h - 2)
        col = sample(frame_bgr, np.clip(xy[:, 0], 0, w - 1.001).astype(np.float32), np.clip(xy[:, 1], 0, h - 1.001).astype(np.float32))
        o = copy.copy(self)
        o.colour = col.astype(np.float32); o.valid = seen
        return o

    def posed(self, par, idx=None):
        """Vertices (all, or those in idx) in the camera's frame for the frame parameters par."""
        P = self.P if idx is None else self.P[idx]
        d = torch.einsum("r,rkc->kc", par["e"], self.pat if idx is None else self.pat[:, idx]) if len(self.pat) else 0.0
        if self.om is not None:
            om = self.om if idx is None else self.om[idx]
            d = d + om[:, None] * (jaw_move(P, self.pivot, par["jrot"][None], par["jsl"][None])[0] - P)
        R = par["R0"] @ _aa(par["drot"][None])[0]
        return (P + d) @ R.T + par["t"]


def params(mo, i):
    """Frame i's parameters as the motion solve left them (torch, double)."""
    T = lambda a: torch.tensor(np.asarray(a, np.float64))
    return dict(R0=T(mo["R"][i]), drot=torch.zeros(3, dtype=torch.float64), t=T(mo["t"][i]), e=T(mo["e"][i]),
                jrot=T(mo["rot"][i]) if mo.get("omega") is not None else torch.zeros(3, dtype=torch.float64),
                jsl=T(mo["slide"][i]) if mo.get("omega") is not None else torch.zeros(3, dtype=torch.float64))


def project(Vc, f, cxy):
    return np.stack([f * Vc[:, 0] / Vc[:, 2] + cxy[0], f * Vc[:, 1] / Vc[:, 2] + cxy[1]], 1)


def window(xy, size, pad=24):
    """The part of the picture (x0, y0, w, h) that holds the points, with a margin."""
    lo = np.maximum(np.floor(xy.min(0)).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(xy.max(0)).astype(int) + pad, np.array(size) - 1)
    return int(lo[0]), int(lo[1]), int(max(hi[0] - lo[0], 8)), int(max(hi[1] - lo[1], 8))


def draw(head, Vc, xy, win, light=None):
    """The head as a picture in the window: colour (h,w,3 float), which face shows at each pixel, the
    barycentric coordinates there, and how squarely each vertex faces the camera."""
    x0, y0, w, h = win
    fid, bary, _ = raster_fast(xy - np.array([x0, y0]), Vc[:, 2], head.faces, (h, w))
    ok = fid >= 0
    if head.valid is not None:                                             # only where this head's colours are known
        good = np.zeros((h, w), bool)
        good[ok] = head.valid[head.faces[fid[ok]]].all(1)
        fid = np.where(good, fid, -1); ok = good
    col = head.colour if light is None else head.colour * light[:, None]
    img = np.zeros((h, w, 3), np.float32)
    img[ok] = (col[head.faces[fid[ok]]] * bary[ok][..., None]).sum(1)
    return img, fid, bary


def match_light(render, frame, mask, sigma):
    """The drawing with its brightness brought to the frame's, smoothly over the face: the light differs
    from frame to frame, and flow should follow the skin's marks, not the shading."""
    m = mask.astype(np.float32)
    k = (0, 0)
    a = cv2.GaussianBlur(frame * m, k, sigma); b = cv2.GaussianBlur(render * m, k, sigma)
    return render * np.clip(a / np.maximum(b, 1e-3), 0.3, 3.0)


def flow_matches(head, par, f, cxy, frame_bgr, origin, log=None):
    """Where the visible vertices of the head are in the frame, by optical flow from a drawing of the
    head at par. frame_bgr is a part of the whole picture whose top-left corner is at origin.
    -> vertex ids, their target positions in the whole picture (px), how far the flow moved them (px)."""
    with torch.no_grad():
        Vc = head.posed(par).numpy()
    xy = project(Vc, f, cxy)
    fh, fw = frame_bgr.shape[:2]
    x0, y0, w, h = window(xy - np.array(origin), (fw, fh))
    win = (x0 + origin[0], y0 + origin[1], w, h)
    img, fid, bary = draw(head, Vc, xy, win)
    ok = fid >= 0
    if ok.sum() < 2000:
        return None
    part = frame_bgr[y0:y0 + h, x0:x0 + w].astype(np.float32)
    g_r = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); g_f = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
    width = np.sqrt(ok.sum())
    g_r = match_light(g_r, g_f, ok, max(width * 0.06, 3.0))
    g_r = np.where(ok, g_r, g_f)                                           # nothing to match outside the head
    a = np.clip(g_r, 0, 255).astype(np.uint8); b = np.clip(g_f, 0, 255).astype(np.uint8)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    fwd = dis.calc(a, b, None); back = dis.calc(b, a, None)
    # the visible vertices, away from the outline, facing the camera
    inner = cv2.erode(ok.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    vis = np.unique(head.faces[fid[inner]])
    R = (par["R0"] @ _aa(par["drot"][None])[0]).numpy()
    facing = -(head.normals[vis] @ R.T)[:, 2]
    vis = vis[facing > FACING_MIN]
    p = xy[vis] - np.array(win[:2])
    inside = (p[:, 0] > 2) & (p[:, 0] < w - 3) & (p[:, 1] > 2) & (p[:, 1] < h - 3)
    vis, p = vis[inside], p[inside]
    if len(vis) < 500:
        return None
    if len(vis) > MAX_POINTS:
        pick = np.random.default_rng(0).choice(len(vis), MAX_POINTS, replace=False)
        vis, p = vis[pick], p[pick]
    mx, my = p[:, 0].astype(np.float32)[None], p[:, 1].astype(np.float32)[None]
    fl = cv2.remap(fwd, mx, my, cv2.INTER_LINEAR)[0]
    q = p + fl
    bk = cv2.remap(back, q[:, 0].astype(np.float32)[None], q[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
    keep = np.linalg.norm(fl + bk, axis=1) < FB_MAX
    return vis[keep], q[keep] + np.array(win[:2]), np.linalg.norm(fl[keep], axis=1), float(keep.mean())


def solve(head, par, f, cxy, vis, uv, hold=0.02):
    """par moved so the vertices vis fall on uv (px). The start is held weakly: one camera cannot tell
    how far away the head is, nor some turns from some shifts."""
    start = {k: v.clone() for k, v in par.items()}
    free = {k: par[k].clone().requires_grad_(True) for k in ("drot", "t", "jrot", "jsl", "e")}
    idx = torch.tensor(vis); target = torch.tensor(uv); cx = torch.tensor(np.asarray(cxy, np.float64))
    mm = 1000.0 * float(par["t"][2]) / f                                   # mm at the head per px
    scale = dict(drot=np.radians(2.0), t=torch.tensor([0.003, 0.003, 0.02 * float(par["t"][2])], dtype=torch.float64),
                 jrot=np.radians(4.0), jsl=0.003, e=None)
    es = float(start["e"].abs().mean()) + 1e-6 if len(start["e"]) else 1.0

    def miss():
        Pc = head.posed({**par, **free}, idx)
        p = f * Pc[:, :2] / Pc[:, 2:3] + cx
        return (p - target) * mm

    def closure():
        for v in free.values():
            v.grad = None
        r2 = (miss() ** 2).sum(-1)
        data = (2 * (torch.sqrt(1 + r2 / SCALE_MM ** 2) - 1) * SCALE_MM ** 2).mean()
        pri = sum((((free[k] - start[k]) / (scale[k] if k != "e" else es)) ** 2).mean() for k in free if free[k].numel())
        open_ = (torch.relu(-free["jrot"][0]) / np.radians(1.0)) ** 2    # a jaw does not close past closed
        v = data + hold * pri + open_
        v.backward()
        return v
    opt = torch.optim.LBFGS([v for v in free.values() if v.numel()], lr=1.0, max_iter=60, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-10, tolerance_change=1e-12)
    opt.step(closure)
    with torch.no_grad():
        left = float(miss().norm(dim=1).median())
    return {**par, **{k: v.detach() for k, v in free.items()}}, left


def register_frame(head, par, f, cxy, frame_bgr, origin, rounds=ROUNDS):
    """A frame's parameters set by dense matches. -> par, and per round: how far the flow moved the
    drawing (median, mm), what the solve left (mm), the share of matches that survived the check."""
    notes = []
    for _ in range(rounds):
        got = flow_matches(head, par, f, cxy, frame_bgr, origin)
        if got is None or len(got[0]) < 500:
            return par, notes, False
        vis, uv, moved, kept = got
        mm = 1000.0 * float(par["t"][2]) / f
        par, left = solve(head, par, f, cxy, vis, uv)
        notes.append((float(np.median(moved)) * mm, left, kept))
    return par, notes, True


# ------------------------------------------------------------------ the made-up case
def _smooth_field(pts, rng, amp, wave=0.04):
    """A smooth random displacement of the points: a few waves of length about `wave`, size about amp."""
    d = np.zeros_like(pts)
    for _ in range(6):
        k = rng.normal(size=3); k *= 2 * np.pi / wave / np.linalg.norm(k)
        d += np.sin(pts @ k + rng.uniform(0, 6.28))[:, None] * rng.normal(size=3)[None]
    return d * amp / np.sqrt(6)


def _neighbour_blur(col, faces, times):
    import scipy.sparse as sp
    n = len(col)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr(); A = A + A.T + sp.eye(n)
    A = sp.diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A
    for _ in range(times):
        col = A @ col
    return col.astype(np.float32)


def benchmark(subject: Path, n_frames=24, log=print):
    """Dense registration on drawn frames whose poses are known. Scores in mm at the head."""
    out = head_dir(subject)
    rows = load_frames(subject)
    mo = head_motion(out); z = np.load(out / "solve.npz"); d = np.load(out / "fused.npz")
    truth = Head(d["verts"], d["faces"], d["colour"], mo)
    rng = np.random.default_rng(1)
    # a head that is not quite the true one, as ours never is: its surface off by about a millimetre,
    # its colours smeared
    off = Head(truth.verts + _smooth_field(truth.verts, rng, 0.001), d["faces"], _neighbour_blur(truth.colour, d["faces"], 6), mo)
    err = np.nan_to_num(mo["err"], nan=99)
    good = [i for i in range(len(rows)) if err[i] <= 1.0]
    px = np.array([z["f"][i] / mo["t"][i][2] for i in good])
    frames = [good[k] for k in np.argsort(px)[np.linspace(0, len(good) - 1, n_frames).astype(int)]]   # small faces to large ones
    res = {k: [] for k in ("start", "exact head", "head off by 1 mm", "exact head, skin moved")}
    t0 = time.time()
    for i in frames:
        f, cxy = float(z["f"][i]), z["cxy"][i]
        true = params(mo, i)
        for case in ("exact head", "head off by 1 mm", "exact head, skin moved"):
            # the frame as a camera would give it: another light, a little blur, noise
            with torch.no_grad():
                Vc = truth.posed(true).numpy()
            if case.endswith("skin moved"):                                # movement the model has no way to describe
                Vc = Vc + _smooth_field(truth.verts, rng, 0.0007)
            xy = project(Vc, f, cxy)
            win = window(xy, (int(rows[i]["size_w"]), int(rows[i]["size_h"])), pad=40)
            R = true["R0"].numpy()
            L = rng.normal(size=3); L[2] = -abs(L[2]) - 0.5; L /= np.linalg.norm(L)
            light = (0.45 + 0.55 * np.clip(-(truth.normals @ R.T) @ L, 0, 1)) * rng.uniform(0.75, 1.2)
            img, fid, _ = draw(truth, Vc, xy, win, light=light)
            bg = cv2.GaussianBlur(rng.uniform(40, 120, img.shape).astype(np.float32), (0, 0), 6)
            img = np.where((fid >= 0)[..., None], img, bg)
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.3)) + rng.normal(0, 3.0, img.shape)
            frame = np.clip(img, 0, 255).astype(np.uint8)
            # a start as far off as the landmark solve's
            start = {k: v.clone() for k, v in true.items()}
            ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
            start["drot"] = torch.tensor(ax * np.radians(rng.uniform(0.8, 1.8)))
            start["t"] = true["t"] + torch.tensor(np.r_[rng.normal(0, 0.0015, 2), rng.normal(0, 0.01 * float(true["t"][2]))])
            start["jrot"] = true["jrot"] + torch.tensor(np.r_[np.radians(rng.normal(0, 3.0)), 0, 0]); start["jrot"][0].clamp_(min=0)
            start["e"] = true["e"] * torch.tensor(rng.uniform(0.6, 1.4, len(true["e"])))
            seen = np.unique(truth.faces[fid[fid >= 0]])

            def score(par, head):
                with torch.no_grad():
                    a = truth.posed(true, torch.tensor(seen)).numpy(); b = truth.posed(par, torch.tensor(seen)).numpy()
                if case.endswith("skin moved"):
                    a = Vc[seen]
                dd = (b - a) * 1000
                Rt = (true["R0"] @ _aa(true["drot"][None])[0]).numpy(); Re = (par["R0"] @ _aa(par["drot"][None])[0]).numpy()
                ang = np.degrees(np.arccos(np.clip((np.trace(Rt.T @ Re) - 1) / 2, -1, 1)))
                return (float(np.median(np.linalg.norm(dd[:, :2], axis=1))), float(np.percentile(np.linalg.norm(dd[:, :2], axis=1), 90)),
                        float(np.median(np.abs(dd[:, 2]))), ang, abs(float(np.degrees(par["jrot"][0] - true["jrot"][0]))))
            if case == "exact head":
                res["start"].append(score(start, truth) + (f / float(true["t"][2]) / 1000,))
            head = off if case == "head off by 1 mm" else truth
            par, notes, ok = register_frame(head, start, f, cxy, frame, win[:2])
            res[case].append(score(par, head) + (f / float(true["t"][2]) / 1000,))
    log(f"dense benchmark: {len(frames)} drawn frames, faces from {min(r[5] for r in res['start']):.1f} to {max(r[5] for r in res['start']):.1f} px per mm; {time.time() - t0:.0f}s")
    log("  where a surface point is put, against where it was drawn (median over frames of the per-frame figure):")
    for k, v in res.items():
        a = np.array(v)
        small, large = a[a[:, 5] < np.median(a[:, 5])], a[a[:, 5] >= np.median(a[:, 5])]
        log(f"  {k:24s} across the picture {np.median(a[:, 0]):.2f} mm (worst tenth of points {np.median(a[:, 1]):.2f}); in depth {np.median(a[:, 2]):.2f} mm; "
            f"head turn off by {np.median(a[:, 3]):.2f} deg; jaw by {np.median(a[:, 4]):.2f} deg | small faces {np.median(small[:, 0]):.2f} mm, large {np.median(large[:, 0]):.2f} mm")
    return res


# ------------------------------------------------------------------ the subject's frames
KEY_ANGLE = 12.0       # degrees: key frames are picked this far apart in view, at least
KEY_REACH = 30.0       # degrees: a frame is matched to a key frame no further than this in view


def _angle(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def key_frames(rows, mo, z, err):
    """The frames the others are matched to: the largest, sharpest views of the head, spread over the
    directions it was filmed from."""
    cand = [i for i in range(len(rows)) if err[i] <= 1.0]
    px = np.array([z["f"][i] / mo["t"][i][2] for i in cand]); sh = np.array([float(rows[i]["sharp"]) for i in cand])
    score = px / np.median(px) * np.clip((sh / np.median(sh)) ** 0.25, 0.7, 1.4)
    keys = []
    for k in np.argsort(-score):
        if all(_angle(mo["R"][cand[k]], mo["R"][j]) > KEY_ANGLE for j in keys):
            keys.append(cand[k])
    return keys


def run(subject: Path, log=print, limit=0):
    """Every usable frame registered against the nearest key frame carried by the fused head:
    head/dense.npz. limit: only this many frames (spread over the list), for a trial."""
    out = head_dir(subject)
    rows = load_frames(subject)
    mo = head_motion(out, dense=False); z = np.load(out / "solve.npz"); d = np.load(out / "fused.npz")
    head = Head(d["verts"], d["faces"], d["colour"], mo)
    err = np.nan_to_num(mo["err"], nan=99)
    N = len(rows)
    read = lambda i: cv2.imread(str(out / "crops" / rows[i]["crop"]))
    org = lambda i: (int(rows[i]["x0"]), int(rows[i]["y0"]))
    keys = key_frames(rows, mo, z, err)
    painted = {}
    R, t, e = mo["R"].copy(), mo["t"].copy(), mo["e"].copy()
    rot, slide = mo["rot"].copy(), mo["slide"].copy()
    left = np.full(N, np.nan); moved = np.full((N, ROUNDS), np.nan); kept = np.full(N, np.nan); done = np.zeros(N, bool); key_of = -np.ones(N, int)
    todo = [i for i in range(N) if err[i] <= FRAME_ERR_MAX and i not in keys]
    if limit:
        todo = [todo[k] for k in np.linspace(0, len(todo) - 1, limit).astype(int)]
    log(f"dense: {len(keys)} key frames, {len(todo)} frames to match to them")
    t0 = time.time()
    for i in todo:
        ang = [_angle(mo["R"][i], mo["R"][k]) for k in keys]
        k = keys[int(np.argmin(ang))]
        if min(ang) > KEY_REACH:
            continue
        if k not in painted:
            painted[k] = head.painted_by(params(mo, k), float(z["f"][k]), z["cxy"][k], read(k), org(k))
        par, notes, ok = register_frame(painted[k], params(mo, i), float(z["f"][i]), z["cxy"][i], read(i), org(i))
        if not ok or len(notes) < ROUNDS:
            continue
        with torch.no_grad():
            R[i] = (par["R0"] @ _aa(par["drot"][None])[0]).numpy(); t[i] = par["t"].numpy(); e[i] = par["e"].numpy()
            rot[i] = par["jrot"].numpy(); slide[i] = par["jsl"].numpy()
        moved[i] = [n[0] for n in notes]; left[i] = notes[-1][1]; kept[i] = notes[-1][2]; done[i] = True; key_of[i] = k
    np.savez(out / ("dense_trial.npz" if limit else "dense.npz"), R=R, t=t, e=e, rot=rot, slide=slide, left=left, moved=moved, kept=kept, done=done, keys=np.array(keys), key_of=key_of)
    if not done.any():
        log("dense: no frame could be matched"); return
    m = moved[done]
    turn = np.array([_angle(mo["R"][i], R[i]) for i in np.where(done)[0]])
    log(f"dense: {int(done.sum())} of {len(todo)} frames registered in {time.time() - t0:.0f}s; the flow moved the drawing by "
        f"{np.median(m[:, 0]):.2f} mm in the first round, {np.median(m[:, 1]):.2f} in the second, {np.median(m[:, -1]):.2f} in the last (median frame); "
        f"the solve left {np.nanmedian(left):.2f} mm; {100 * np.nanmedian(kept):.0f}% of matches passed the there-and-back check")
    log(f"dense: against the landmark solve the head turned by {np.median(turn):.2f} deg (90%: {np.percentile(turn, 90):.2f}), "
        f"moved {np.median(np.linalg.norm((t - mo['t'])[done][:, :2], axis=1)) * 1000:.2f} mm across the picture; the jaw changed by "
        f"{np.median(np.abs(np.degrees(rot[done][:, 0] - mo['rot'][done][:, 0]))):.2f} deg")


def main(argv=None):
    from .paths import subject_dir
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[1] not in ("bench", "run", "trial"):
        print(__doc__); return 1
    sub = subject_dir(argv[0])
    if argv[1] == "trial":                                                 # a quick look: 40 frames, head/dense_trial.npz
        run(sub, limit=40)
    else:
        (benchmark if argv[1] == "bench" else run)(sub)
    return 0


if __name__ == "__main__":
    sys.exit(main())
