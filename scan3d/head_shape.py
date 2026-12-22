"""The head's shape from what the frames measure about shape, with no colours involved.

Two measurements, both taken in every frame and both carried to the head at rest by that frame's pose
and jaw angle:

  outlines  where bare skin meets the background (the profile of forehead, nose, lips and chin, the
            edge of a cheek or an ear) the surface turns away from the camera exactly there. The head
            drawn in that pose must have its own outline on the same line.
  normals   the normal map says which way the skin faces at every pixel. An edge of the mesh must lie
            across the normals seen at its two ends.

The mesh (the body model's head, already pulled to the landmarks) is moved so that both hold in all
frames at once, staying smooth where nothing is measured. Every fifth frame is kept out of the fit;
the outline miss on those frames is the score.

    python -m scan3d.head_shape SUBJECT            # fit: head/shape.npz, and the score before and after
    python -m scan3d.head_shape SUBJECT score      # only the score of the mesh as it is
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .head import (RELIEF_CLASSES, HeadMesh, _laplacian, head_dir, head_motion, head_setup, jaw_move, load_frames,
                   raster_fast, vertex_normals)
from .sapiens import CLASSES

CAP_MM = 8.0           # an outline further off than this is something in the way, not shape
ERR_MAX = 1.0          # mm: only frames the motion solve fitted this well
HOLD = 5               # every HOLD-th frame is kept out of the fit
ROUNDS = 6
GRAZE = 0.5            # a vertex can be on the outline if it faces the camera less than this (cosine)
FACING_MIN = 0.3       # a normal is read where the surface faces the camera at least this much
ODD_DEG = 30.0         # a seen normal this far from the others' mean counts for little
W_OUTLINE, W_NORMAL, W_LANDMARK, W_SMOOTH, W_STAY = 0.5, 1.0, 0.3, 4.0, 0.1
SKIN = RELIEF_CLASSES  # bare skin


def seen_outline(seg):
    """Pixels of the segmentation where bare skin touches the background: (h,w) bool."""
    skin = np.isin(seg, [CLASSES.index(c) for c in SKIN]).astype(np.uint8)
    bg = (seg == CLASSES.index("Background")).astype(np.uint8)
    return (skin > 0) & (cv2.dilate(bg, np.ones((3, 3), np.uint8)) > 0)


class Frames:
    """What every good frame measures, and how the mesh is carried into it."""

    def __init__(self, subject: Path):
        out = head_dir(subject)
        self.out = out
        self.rows = load_frames(subject)
        self.mo = head_motion(out); self.z = np.load(out / "solve.npz"); m = np.load(out / "mesh.npz")
        mk = np.load(out / "masks.npz"); self.seg, self.Ms = mk["seg"], mk["M"]
        nf = np.load(out / "normals.npz"); self.nz, self.Mn = nf["normal"], nf["M"]
        self.eye = m["eye"]
        self.faces_all = m["faces"]
        self.faces = m["faces"][~m["eye"][m["faces"]].any(1)]
        err = np.nan_to_num(self.mo["err"], nan=99)
        self.good = [i for i in range(len(self.rows)) if err[i] <= ERR_MAX]
        self.held = [i for i in self.good if (int(self.rows[i]["frame"]) * 2654435761 % 2 ** 32) % HOLD == 0]
        self.train = [i for i in self.good if i not in self.held]
        self.skin_ids = np.array([CLASSES.index(c) for c in SKIN])
        self.Rj = {}

    def carry(self, V, i):
        """The mesh V (at rest) in frame i's camera: (n,3), and the 3x3 turn each vertex got (n,3,3)."""
        mo = self.mo
        d = np.tensordot(mo["e"][i], mo["pats"], axes=(0, 0)) if len(mo["pats"]) else 0.0
        R = mo["R"][i]
        Mv = np.broadcast_to(R, (len(V), 3, 3))
        if mo["omega"] is not None:
            from .body_model import axis_angle_to_matrix
            Vt = torch.tensor(V)
            jm = jaw_move(Vt, torch.tensor(mo["pivot"]), torch.tensor(mo["rot"][i:i + 1]), torch.tensor(mo["slide"][i:i + 1]))[0].numpy()
            om = mo["omega"][:, None]
            d = d + om * (jm - V)
            Rj = axis_angle_to_matrix(torch.tensor(mo["rot"][i:i + 1]))[0].numpy()
            Mv = np.where((mo["omega"] > 0.5)[:, None, None], R @ Rj, R)
        return (V + d) @ R.T + mo["t"][i], Mv

    def look(self, V, vn, i):
        """Frame i's measurements of the mesh V (vn: its vertex normals at rest).
        -> normals: vertex ids, the normal seen there carried to rest (k,3), weight (k,)
           outline: vertex ids, the row (k,3) that turns a move of the vertex (m, at rest) into a move
                    across the outline (m), how far the real outline is that way (mm), weight (k,)"""
        z, mo = self.z, self.mo
        Vc, Mv = self.carry(V, i)
        f, cxy = float(z["f"][i]), z["cxy"][i]
        xy = np.stack([f * Vc[:, 0] / Vc[:, 2] + cxy[0], f * Vc[:, 1] / Vc[:, 2] + cxy[1]], 1)
        Ms = self.Ms[i]
        xs = xy @ Ms[:, :2].T + Ms[:, 2]
        seg = self.seg[i]; h, w = seg.shape
        fid, _, _ = raster_fast(xs, Vc[:, 2], self.faces, (h, w))
        shown = fid >= 0
        if shown.sum() < 500:
            return None
        nc = np.einsum("nij,nj->ni", Mv, vn)                               # the mesh's own normals, in the camera
        facing = -nc[:, 2]
        vis = np.zeros(len(V), bool); vis[np.unique(self.faces[fid[shown]])] = True
        px, py = np.round(xs[:, 0]).astype(int), np.round(xs[:, 1]).astype(int)
        inside = (px >= 1) & (px < w - 1) & (py >= 1) & (py < h - 1)
        cls = np.full(len(V), -1); cls[inside] = seg[py[inside], px[inside]]
        size = f / float(mo["t"][i][2]) / 1000.0                           # px per mm in the frame
        mm_px = 1.0 / (size * float(Ms[0, 0]))                             # mm per px of the segmentation
        # normals
        Mn = self.Mn[i]; S = self.nz.shape[1]
        xn = xy @ Mn[:, :2].T + Mn[:, 2]
        k = np.where(vis & (facing > FACING_MIN) & np.isin(cls, self.skin_ids) & (xn[:, 0] > 1) & (xn[:, 0] < S - 2) & (xn[:, 1] > 1) & (xn[:, 1] < S - 2))[0]
        x0, y0 = xn[k, 0].astype(int), xn[k, 1].astype(int); a, b = (xn[k, 0] - x0)[:, None], (xn[k, 1] - y0)[:, None]
        N = self.nz[i].astype(np.float32)
        n = (N[y0, x0] * (1 - a) + N[y0, x0 + 1] * a) * (1 - b) + (N[y0 + 1, x0] * (1 - a) + N[y0 + 1, x0 + 1] * a) * b
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        n_rest = np.einsum("nji,nj->ni", Mv[k], n)
        moved = np.linalg.norm(Vc[k] - (V[k] @ mo["R"][i].T + mo["t"][i]), axis=1) * 1000       # mm: skin that has moved has turned too
        w_n = size * facing[k] / (1 + (moved / 2.0) ** 2)
        # outline
        m8 = shown.astype(np.uint8)
        edge = shown & (cv2.erode(m8, np.ones((3, 3), np.uint8)) == 0)
        obs = seen_outline(seg)
        rim = (np.zeros(0, int), np.zeros((0, 3)), np.zeros(0), np.zeros(0))
        if edge.sum() >= 20 and obs.sum() >= 20:
            ey, ex = np.nonzero(edge)
            tri = self.faces[fid[ey, ex]]
            near = np.argmin(((xs[tri] - np.stack([ex, ey], 1)[:, None]) ** 2).sum(-1), 1)
            rv = np.unique(tri[np.arange(len(tri)), near])
            rv = rv[(np.abs(facing[rv]) < GRAZE) & inside[rv]]
            dist, lab = cv2.distanceTransformWithLabels((~obs).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            oy, ox = np.nonzero(obs)
            at = np.zeros((lab.max() + 1, 2)); at[lab[oy, ox]] = np.stack([ox, oy], 1)
            c = at[lab[py[rv], px[rv]]]
            vec = c - xs[rv]
            n2 = nc[rv, :2] / np.maximum(np.linalg.norm(nc[rv, :2], axis=1, keepdims=True), 1e-6)   # outward, in the picture
            along = (vec * n2).sum(1)
            far = np.linalg.norm(vec, axis=1)
            ok = (far * mm_px < CAP_MM) & (np.abs(along) >= 0.6 * far - 0.5)
            rv, n2, along = rv[ok], n2[ok], along[ok]
            rows_ = np.einsum("nc,ncj->nj", n2, Mv[rv][:, :2, :])          # d(across the outline)/d(vertex at rest)
            rim = (rv, rows_, along * mm_px, np.full(len(rv), min(size, 3.0)))
        return (k, n_rest, w_n), rim

    def gather(self, V, frames):
        vn = vertex_normals(V, self.faces_all)
        nrm, rims = [], []
        for i in frames:
            got = self.look(V, vn, i)
            if got is None:
                continue
            nrm.append(got[0]); rims.append((i,) + got[1])
        return nrm, rims


def mean_normals(n, nrm):
    """One normal per vertex from all the frames that saw it: a weighted mean, with the ones far from
    it counted down. -> (n,3) unit (zero where unseen), how much stands behind each (n,)."""
    ids = np.concatenate([a[0] for a in nrm]); N = np.concatenate([a[1] for a in nrm]); w = np.concatenate([a[2] for a in nrm])
    ww = w.copy()
    for _ in range(3):
        acc = np.zeros((n, 3)); np.add.at(acc, ids, N * ww[:, None])
        mean = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-9)
        ang = np.degrees(np.arccos(np.clip((N * mean[ids]).sum(1), -1, 1)))
        ww = w / (1 + (ang / ODD_DEG) ** 2)
    conf = np.zeros(n); np.add.at(conf, ids, ww)
    spread = np.zeros(n); np.add.at(spread, ids, ww * ang); spread /= np.maximum(conf, 1e-9)
    return mean, conf, spread


def score(got, name, log=print, vn=None):
    """Both measures of a mesh on some frames: got is gather's result, vn the mesh's vertex normals."""
    nrm, rims = got
    d = np.concatenate([r[3] for r in rims]) if rims else np.zeros(1)
    if vn is not None:
        ang = np.concatenate([np.degrees(np.arccos(np.clip((a[1] * vn[a[0]]).sum(1), -1, 1))) for a in nrm])
        w = np.concatenate([a[2] for a in nrm]); o = np.argsort(ang); cw = np.cumsum(w[o])
        log(f"shape: {name:28s} the skin faces {ang[o][np.searchsorted(cw, 0.5 * cw[-1])]:.1f} deg away from the normals seen (weighted median; "
            f"worst tenth {ang[o][np.searchsorted(cw, 0.9 * cw[-1])]:.1f})")
    log(f"shape: {name:28s} outline off by {np.median(np.abs(d)):.2f} mm at the median point, {np.percentile(np.abs(d), 90):.2f} mm at the worst tenth "
        f"({len(d)} points in {len(rims)} frames); the head falls short of the real outline by over 1 mm at {100 * (d > 1).mean():.0f}% of them, "
        f"reaches past it at {100 * (d < -1).mean():.0f}%")
    return float(np.median(np.abs(d)))


def fit(subject: Path, log=print, rounds=ROUNDS):
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    F = Frames(subject)
    z = F.z; out = F.out
    S = head_setup(subject)
    hm = HeadMesh(S, z["att_f"], z["att_b"], z["use"] & ~z["on_eye"])
    V = F.mo["verts"].copy(); V0 = V.copy()
    n = len(V)
    Xl = (np.load(out / "jaw.npz")["X"] if (out / "jaw.npz").exists() else z["X"])[hm.ks]
    e = np.concatenate([F.faces[:, [0, 1]], F.faces[:, [1, 2]], F.faces[:, [2, 0]]]); e = np.unique(np.sort(e, 1), axis=0)
    L = _laplacian(F.faces, n)
    hw = S["head_w"][hm.ids]
    t0 = time.time()
    log(f"shape: {len(F.train)} frames to fit, {len(F.held)} kept out; {n} vertices")
    first = score(F.gather(V, F.held), "landmark mesh, frames kept out", log, vertex_normals(V, F.faces_all))
    I3 = sp.identity(3, format="csr")
    for rnd in range(rounds):
        nrm, rims = F.gather(V, F.train)
        Nm, conf, spread = mean_normals(n, nrm)
        cm = np.median(conf[conf > 0])
        rows, rhs = [], []
        # normals: every edge lies across the normals seen at its ends
        ok = (conf[e[:, 0]] > 0.05 * cm) & (conf[e[:, 1]] > 0.05 * cm)
        ee = e[ok]
        Ne = Nm[ee[:, 0]] + Nm[ee[:, 1]]; Ne /= np.maximum(np.linalg.norm(Ne, axis=1, keepdims=True), 1e-9)
        we = W_NORMAL * np.sqrt(np.minimum(np.minimum(conf[ee[:, 0]], conf[ee[:, 1]]) / cm, 1.0)) / (np.linalg.norm(V[ee[:, 0]] - V[ee[:, 1]], axis=1) * 1000 / 3.0)
        k = len(ee); r_ = np.repeat(np.arange(k), 6)
        c_ = np.stack([ee[:, 0] * 3, ee[:, 0] * 3 + 1, ee[:, 0] * 3 + 2, ee[:, 1] * 3, ee[:, 1] * 3 + 1, ee[:, 1] * 3 + 2], 1).ravel()
        v_ = (np.concatenate([Ne, -Ne], 1) * we[:, None] * 1000).ravel()
        rows.append(sp.coo_matrix((v_, (r_, c_)), (k, 3 * n))); rhs.append(np.zeros(k))
        # outlines: the vertex on the outline moves across it by what is missing
        rv = np.concatenate([r[1] for r in rims]); rr = np.concatenate([r[2] for r in rims]); miss = np.concatenate([r[3] for r in rims]); wr = np.concatenate([r[4] for r in rims])
        wo = W_OUTLINE * wr / (1 + (miss / 3.0) ** 2) * np.sqrt(len(ee) / max(len(rv), 1))
        k = len(rv); r_ = np.repeat(np.arange(k), 3); c_ = (rv[:, None] * 3 + np.arange(3)).ravel()
        A = sp.coo_matrix(((rr * wo[:, None] * 1000).ravel(), (r_, c_)), (k, 3 * n)).tocsr()
        rows.append(A); rhs.append(A @ V.ravel() + wo * miss)
        # landmarks, smoothness of the move, and staying put where nothing is measured
        Al = sp.kron(hm.Am, I3, format="csr") * (W_LANDMARK * 1000 * np.sqrt(len(ee) / hm.Am.shape[0] / 3))
        rows.append(Al); rhs.append(Al @ np.zeros(3 * n) + (Xl * (W_LANDMARK * 1000 * np.sqrt(len(ee) / hm.Am.shape[0] / 3))).ravel())
        Ls = sp.kron(L, I3, format="csr") * (W_SMOOTH * 1000)
        rows.append(Ls); rhs.append(Ls @ V.ravel())
        measured = np.zeros(n); measured[np.unique(ee)] = 1; measured[np.unique(rv)] = 1
        stay = W_STAY + 3.0 * np.clip((0.95 - hw) / 0.45, 0, 1) + 10.0 * F.eye   # what is not measured follows its neighbours
        St = sp.diags(np.repeat(stay, 3) * 1000)
        rows.append(St); rhs.append(St @ V.ravel())
        A = sp.vstack(rows).tocsr(); b = np.concatenate(rhs)
        Vn = spsolve((A.T @ A).tocsc(), A.T @ b).reshape(n, 3)
        step = Vn - V
        for vs, near in hm.balls:                                          # the eyeballs follow the skin around them
            step[vs] = step[near].mean(0)
        V = V + step
        log(f"shape: round {rnd + 1}: normals on {int((conf > 0.05 * cm).sum())} vertices (seen ones differ from their mean by {np.median(spread[conf > 0.05 * cm]):.1f} deg), "
            f"{len(rv)} outline points off by {np.median(np.abs(miss)):.2f} mm; the mesh moved {np.median(np.linalg.norm(step, axis=1)) * 1000:.2f} mm "
            f"(99%: {np.percentile(np.linalg.norm(step, axis=1), 99) * 1000:.2f}); {time.time() - t0:.0f}s")
    last = score(F.gather(V, F.held), "fitted shape, frames kept out", log, vertex_normals(V, F.faces_all))
    mv = np.linalg.norm(V - V0, axis=1) * 1000
    log(f"shape: against the landmark mesh the surface moved {np.median(mv):.1f} mm at the median, {np.percentile(mv, 99):.1f} mm at most (99%)")
    np.savez(out / "shape.npz", verts=V, faces=F.faces_all, before=V0, eye=F.eye)
    return first, last


def main(argv=None):
    from .paths import subject_dir
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__); return 1
    sub = subject_dir(argv[0])
    if len(argv) > 1 and argv[1] == "score":
        F = Frames(sub)
        score(F.gather(F.mo["verts"], F.held), "mesh as it is, frames kept out", vn=vertex_normals(F.mo["verts"], F.faces_all))
        return 0
    fit(sub)
    return 0


if __name__ == "__main__":
    sys.exit(main())
