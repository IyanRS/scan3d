"""Checks the moving eyebrows (scan3d/face/brows.py): photos of a head whose brows go up, down and together by known amounts, in changing
light and with noise; how far they went must be found from the photos, and where
these are only a smear, with the help of landmarks. A pose that is plainly wrong must be put right, the rest kept.

    python tests/brows_term.py
"""
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from face_made_up import MP, Model, State, check, done, heads, save
from scan3d.face import brows
from scan3d.face.common import cu, enc
from scan3d.face.paint import Painter

rng = np.random.default_rng(1)
M = Model(MP)
n = {"fit": 24, "held": 8}
E = {t: heads(M, rng.uniform(-40, 40, k), seed=k, scale=1700.) for t, k in n.items()}
for t in E:
    E[t]["names"] = np.array([f"{t}_{i:06d}.png" for i in range(n[t])])
names = np.concatenate([E[t]["names"] for t in n])
X = E["fit"]["X"]
mid = brows.between_eyes(X)
q = (X - mid) * 1e3
spots = np.flatnonzero(brows.still(X, np.where(np.arange(len(X))[:, None] < 3931, X, np.nan)))
spots = spots[np.linspace(0, len(spots) - 1, 200).astype(int)]
BAD = 3
SMEAR = [2, 5]                                       # held photos too blurred to show a brow
arc = lambda x: 15 - 5 * ((np.abs(x) - 31) / 22 + .1) ** 2
on_brow = [np.argmin(np.linalg.norm(np.c_[q[:3931, :2] - [x, arc(x)], np.minimum(q[:3931, 2] + 30, 0)], axis=1))
    for x in np.r_[np.linspace(14, 48, 9), -np.linspace(14, 48, 8)]]
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    d, true, kp = Path(d), {}, []
    for t in n:
        H = save(d, t, E[t])
        np.savez(H / f"eyelids_{t}.npz", **{e: np.zeros((n[t], 2, 4)) for e in "LR"})
        up = rng.uniform(-4, 4, n[t])
        a = np.stack([up, rng.normal(0, 1, n[t]), rng.normal(0, .7, n[t]), 0 * up, rng.normal(0, .7, n[t]), 0 * up], 1)
        true[t] = {e: a + np.c_[rng.normal(0, .5, n[t]), np.zeros((n[t], 5))] for e in "LR"}
    np.savez(H / "crop_skin.npz", names=names, skin=np.ones((len(names), 512, 512), bool))
    np.savez(H / "crop_kp.npz", names=names, kp=np.zeros((len(names), 308, 3)), noise=np.ones((len(names), 308)))
    for t in n:
        p = Painter(d, t)
        s = p.s
        s.P = brows.move(s.X, s.P, true[t])
        p.set_lids(None)
        s.C = s.cam(s.P)
        for i in range(s.N):
            Y = (p.points(i, (0, 0, 512), 512, V=s.X) - cu(mid)) * 1e3
            _, N, on, ey = p.layers(i, (0, 0, 512), 512)
            u = (Y[..., 0].abs() - 31) / 22
            line = 15 - 5 * (u + .1) ** 2                                # an arched brow, darkest inside
            v = -1.1 * torch.sigmoid((3 - (Y[..., 1] - line).abs()) / .5) * torch.sigmoid((1 - u.abs()) / .06) * (Y[..., 2] > -30)
            v = v + .08 * torch.sin(Y[..., 0] * .9) * torch.sin(Y[..., 1] * .7 + 1)
            to = torch.nn.functional.normalize(cu([rng.uniform(-1, 1), rng.uniform(-1, 0), -1.]), dim=0)
            x = torch.exp(v)[..., None] * cu([.35, .22, .16]) * (.4 + .8 * (N @ to).clamp_min(0))[..., None]
            x = torch.where(ey[..., None], cu([.1, .1, .1]), x) * on[..., None] + .02
            x = enc(x.cpu().numpy()) * 255
            x = cv2.GaussianBlur(x, (0, 0), 9. if t == "held" and i in SMEAR else rng.uniform(.4, 1.4)) + rng.normal(0, 3, x.shape)
            cv2.imwrite(str(d / "head" / "crops" / s.names[i]), np.clip(x, 0, 255)[..., ::-1].astype(np.uint8))
        k = np.zeros((s.N, 308, 3))
        k[:, :200, :2] = s.pix(s.C)[:, spots] + rng.normal(0, 1, (s.N, 200, 2))
        k[:, brows.BROW, :2] = s.pix(s.C)[:, on_brow] + rng.normal(0, 1, (s.N, len(on_brow), 2))
        k[..., :200, 2] = 1
        kp.append(k)
    np.savez(H / "crop_kp.npz", names=names, kp=np.concatenate(kp), noise=np.ones((len(names), 308)))
    z = E["fit"]
    R, tt, c = z["R"].copy(), z["t"].copy(), z["P"][BAD, :3931].mean(0)
    R[BAD] = Rotation.from_rotvec([.05, .16, 0]).as_matrix() @ R[BAD]
    tt[BAD] = (z["R"][BAD] @ c + z["t"][BAD]) * 1.08 + [.004, 0, 0] - R[BAD] @ c
    np.savez(H / "eyestate_fit.npz", **{**z, "R": R, "t": tt})
    pix = lambda s_: s_.q[:, :3931]
    good = (lambda C: z["f"][:, None, None] * C[..., :2] / C[..., 2:] + z["pp"][:, None])(
        np.einsum("nij,nvj->nvi", z["R"], z["P"]) + z["t"][:, None])[:, :3931]
    mm = 1e3 / 1700
    before = np.linalg.norm(pix(State(d, "fit"))[BAD] - good[BAD], axis=1).mean() * mm
    brows.right_poses(d)
    s = State(d, "fit")
    off = np.linalg.norm(pix(s) - good, axis=2).mean(1) * mm
    check(f"wrong pose put right, mm off (was {before:.1f})", off[BAD], 1.)
    check("the other poses moved, mm", np.delete(off, BAD).max(), 1e-3)
    brows.fit_brows(d)
    for t in n:
        s = State(d, t)
        a = brows.of(s)
        got = np.stack([a[e] for e in "LR"], 1)[..., 0]
        want = np.stack([true[t][e] for e in "LR"], 1)[..., 0]
        o = np.median(got - want)              # where they rest is anybody's guess
        check(f"{t}: brow height, mm off (spread {want.std():.1f})", np.median(np.abs(got - want - o)), .5)
        if t == "held":
            check("held: the same in smeared photos, at worst", np.abs(got - want - o)[SMEAR].max(), 1.5)
        check(f"{t}: brow height, worst tenth", np.quantile(np.abs(got - want - o), .9), 1.2)
        base = State(d, t, brows=False)
        far = (q[:, 1] < 1.9) | (q[:, 1] > 50.1)
        check(f"{t}: skin elsewhere moved, mm", np.abs(s.P - base.P)[:, far].max() * 1e3, 1e-6)
done("brows")
