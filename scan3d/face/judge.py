"""Compares the drawn head with photos it never used."""
import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch

from ..facefit import Model, Pixels, normals
from . import fine
from .common import EPS, MP, State, T32, gl, label_in, lids_of, lin, number, photo
from .heads import Crops
from .lids import rig_of, with_lids
from .lips import labels
from .paint import Mouth
from .skin import RES, blur, clip_of, flow_one, native

BANDS = ((.5, 1), (1, 2), (2, 4), (4, 8))            # sizes of detail, mm


def skin_score(sub, fit, tags):
    """How much of the detail in unseen photos each skin map has, by size of detail: strength against the photo's, likeness as
    placed, and likeness after a small measured shift."""
    d, st = Crops(sub), State(sub, "held")
    P2 = with_lids(st, rig_of(st), lids_of(st))
    M = Model(MP)
    fcs, uvf, uv0 = fine.skin()
    row_ = {str(n): i for i, n in enumerate(d.names)}
    tx = {t: torch.tensor(np.load(d.H / f"skin_{fit}{t}.npz")["log"].astype(np.float32),
        device="cuda")[None].contiguous() for t in tags}
    RR = {t: [] for t in tags}
    lipd = M.v[torch.cat(M.lips)]
    near = torch.cdist(T32(fine.rest(M.v.cpu().numpy())), lipd.float()).min(1).values
    for i in range(st.N):
        im, k = native(st.sub, st.names[i])
        V = fine.posed(st, i, P2[i])
        C = st.R[i] @ V.T
        C = C.T + st.t[i]
        nr = normals(torch.tensor(V, device="cuda")[None], fcs.long())[0].float()
        v = torch.cat([T32(st.f[i] * C[:, :2] / C[:, 2:] + st.pp[i]), T32(C[:, 2:]), nr, near[:, None]], 1)
        r_, _ = dr.rasterize(gl(), clip_of(v[:, :2], v[:, 2]), fcs, (RES, RES))
        a, _ = dr.interpolate(v[None, :, 3:].contiguous(), r_, fcs)
        uv, _ = dr.interpolate(uv0[None].contiguous(), r_, uvf)
        on = r_[0, ..., 3] > 0
        nn = torch.nn.functional.normalize(a[0, ..., :3], dim=-1)
        g = (torch.arange(RES, device="cuda") + .5) / RES * 2 - 1
        yy, xx = torch.meshgrid(g, g, indexing="ij")
        G0 = torch.stack([xx, yy], 2)[None]
        ph = torch.nn.functional.grid_sample(im, G0, align_corners=False)[0].permute(1, 2, 0)
        mk = torch.nn.functional.grid_sample(T32(cv2.erode(d.mask[row_[st.names[i]]].astype(np.uint8),
            np.ones((9, 9))).astype(np.float32))[None, None], G0, align_corners=False)[0, 0] > .5
        ok = on & mk & ((nn @ T32(st.R[i, 2])) < -.4)
        if ok.sum() < 6000:
            continue
        pm = 2 / float(st.mm("L")[i])
        pn = k / float(st.mm("L")[i])
        B = Pixels.shading_basis(nn)
        o = ok.float()[None]
        for t in tags:
            x = dr.texture(tx[t], uv.contiguous(), filter_mode="linear")[0]
            b, l = B[ok][::7], (ph - x)[ok][::7]
            w = torch.ones(len(b), device="cuda")
            for _ in range(8):
                c = torch.linalg.solve((b * w[:, None]).T @ b + torch.eye(16, device="cuda") * 2e-2 * w.sum(),
                    (b * w[:, None]).T @ l)
                w = 1 / (1 + ((l - b @ c).pow(2).mean(1).sqrt() / .25) ** 2)
            lit = x + B @ c
            y = lit.mean(2)
            p = ph.mean(2)
            f, _, mv = flow_one((y.cpu().numpy(), p.cpu().numpy(), ok.cpu().numpy(), pm))
            pw = torch.nn.functional.grid_sample(p[None, None], G0 + T32(f).permute(1, 2, 0)[None] * 2 / RES,
                align_corners=False)[0, 0]
            rw = []
            for lo, hi in BANDS:
                bp = lambda v: (lambda e: e(lo) - e(hi))(lambda m_: blur((v[None] * o), max(.45, m_ * pm / 2)) / blur(o,
                    max(.45, m_ * pm / 2)).clamp_min(.05))[0][ok]
                u, v0, v1 = bp(y), bp(p), bp(pw)
                cc = lambda a_, b_: float((a_ * b_).mean() / (a_.pow(2).mean() * b_.pow(2).mean()).sqrt())
                rw += [float(u.std() / v0.std()), cc(u, v0), cc(u, v1)] if lo * pn > .7 else [np.nan] * 3
            RR[t].append(rw + [mv])
    for t, v_ in RR.items():
        m = np.nanmedian(np.array(v_), 0)
        print(f"skin {t}: {len(v_)} shots, {m[-1]:.2f} mm left to shift")
        for n, (lo, hi) in enumerate(BANDS):
            print(f"  {lo}-{hi} mm: strength {m[3 * n]:.0%}, likeness {m[3 * n + 1]:.2f}, shifted {m[3 * n + 2]:.2f}")
    return {t: np.array(v) for t, v in RR.items()}


def mouth_score(sub, fit, skin, tag="held", **k):
    """Likeness of the light and dark inside the lips, per shot: (frame, likeness, typical miss in log, spread in photo, drawn)."""
    p = Mouth(sub, tag, fit, skin, **k)
    s = p.s
    LAB, _ = labels(s)
    R = []
    for i in range(s.N):
        l0 = LAB[i]
        if np.isin(l0, (26, 27)).sum() * s.mm("L")[i] ** 2 < 20:
            continue
        im, k = s.native(i)
        c = p.light(i, im)
        bx = p.mbox(i)
        N = 280
        mm = bx[2] / N * s.mm("L")[i]
        a, b = (np.log(lin(cv2.GaussianBlur(q, (0, 0), .25 / mm)[..., ::-1] / 255.) + EPS).mean(2)
            for q in (photo(im, k, bx, N), p.paint(i, bx, N, c, sun=p.sun(i, im))))
        l = label_in(l0, bx, N)
        t = np.isin(l, (26, 27)).astype(np.uint8)
        m = (cv2.dilate(t, np.ones((3, 3), np.uint8), iterations=int(1.5 / mm)) > 0) & ~np.isin(l, (24, 25, 28))
        d = b - a
        d = d - np.median(d[m])
        R.append((number(s.names[i]), np.corrcoef(a[m], b[m])[0, 1], np.sqrt((d[m] ** 2).mean()), a[m].std(),
            b[m].std()))
    if not R:
        print("mouth: no unseen shot shows teeth")
        return R
    R = np.array(R)
    print(f"mouth, {len(R)} shots: likeness {np.median(R[:, 1]):.3f}, typical miss {np.median(R[:, 2]):.3f} log, light-dark "
        f"spread {np.median(R[:, 3]):.2f} in the photo, {np.median(R[:, 4]):.2f} drawn")
    return R


def mouth_brightness(sub, fit, skin, tag="held"):
    """Drawn brightness against the photo's, by part of the mouth."""
    p = Mouth(sub, tag, fit, skin)
    s = p.s
    LAB, _ = labels(s)
    R = {k: [] for k in ("upper teeth", "lower teeth", "inside")}
    C = {k: [] for k in R}
    for i in range(s.N):
        l0 = LAB[i]
        if np.isin(l0, (26, 27, 28)).sum() * s.mm("L")[i] ** 2 < 20:
            continue
        im, k = s.native(i)
        c = p.light(i, im)
        bx = p.mbox(i)
        N = 160
        kind, n, back, W, opn, _ = p.mouth(i, bx, N)
        a = np.log(lin(photo(im, k, bx, N)[..., ::-1] / 255.) + EPS).mean(2)
        b = np.log(lin(p.paint(i, bx, N, c, sun=p.sun(i, im))[..., ::-1] / 255.) + EPS).mean(2)
        l = label_in(l0, bx, N)
        K, w = kind.cpu().numpy(), W.cpu().numpy()
        er = lambda m: cv2.erode(m.astype(np.uint8), np.ones((3, 3))) > 0
        for t, m in (("upper teeth", er((K == 0) & (w < 14)) & (l == 27)), ("lower teeth", er((K == 0) & (w >= 14))
                & (l == 26)), ("inside", er(K == 4) & np.isin(l, (26, 27, 28)))):
            if m.sum() > 40:
                R[t].append(np.median(b[m]) - np.median(a[m]))
                C[t].append((np.percentile(a[m], 90) - np.percentile(a[m], 10), np.percentile(b[m], 90)
                    - np.percentile(b[m], 10)))
    for t in R:
        if R[t]:
            print(f"  {t}: {len(R[t])} shots, drawn/photo brightness {np.exp(np.median(R[t])):.2f}; light-dark range photo "
                f"{np.median([x[0] for x in C[t]]):.2f}, drawn {np.median([x[1] for x in C[t]]):.2f}")
    return R, C
