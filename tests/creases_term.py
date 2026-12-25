"""Checks lines that come and go with the face (scan3d/face/creases.py): heads are drawn with forehead lines as deep as the brows are high,
and frown lines as deep as they are low, under a lamp that stands elsewhere in every photo. Both must be found, and be there in photos not
learned from, although the skin map knows nothing of them; also where a photo is too blurred to show any. A head without any must stay
without.

    python tests/creases_term.py [lines | none]
"""
import sys
import tempfile

import cv2
import numpy as np
import torch

from face_made_up import MP, Model, check, done, heads, save
from scan3d.face import brows, creases, paint
from scan3d.face.common import cu

rng = np.random.default_rng(3)
M = Model(MP)
n = {"fit": 18, "held": 6}
yy, xx = np.meshgrid(creases.YS, creases.XS, indexing="ij")
ditch = lambda d, w=.7: -np.exp(-(d / w) ** 2)
across = sum(ditch(yy - y - 3 * np.cos(xx / 30)) for y in (38., 45., 52.)) * np.clip((40 - np.abs(xx)) / 10, 0, 1)
between = sum(ditch(np.abs(xx) - x) for x in (4., 9.)) * np.clip((9 - np.abs(yy - 22)) / 4, 0, 1)
TRUE = np.stack([across, between]) * .22
SMEARED = {"fit": [2, 7, 12], "held": [1, 4]}        # photos of a head that moved


def run(d, deep):
    up, H = {}, None
    names = []
    for t, k in n.items():
        E = heads(M, rng.uniform(-25, 25, k), seed=k, scale=2300.)
        E["names"] = np.array([f"{t}_{i:06d}.png" for i in range(k)])
        names.append(E["names"])
        H = save(d, t, E)
        up[t] = rng.uniform(-1, 1, k)
        a = np.zeros((k, 6))
        a[:, 0] = up[t] * 3
        np.savez(H / f"brows_{t}.npz", L=a, R=a, names=E["names"])
        np.savez(H / f"eyelids_{t}.npz", **{e: np.zeros((k, 2, 4)) for e in "LR"})
    names = np.concatenate(names)
    np.savez(H / "crop_skin.npz", names=names, skin=np.ones((len(names), 512, 512), bool))
    np.savez(H / "crop_kp.npz", names=names, kp=np.zeros((len(names), 308, 3)), noise=np.ones((len(names), 308)))
    np.savez(H / "skin_x.npz", log=np.full((64, 64, 3), np.log([.35, .22, .16]), np.float16))
    amount = {t: np.stack([np.clip(u, 0, 1), np.clip(-u, 0, 1)], 1) for t, u in up.items()}
    D = paint.sphere()
    suns, S, Z, base = {}, {}, {}, None
    for t in n:
        p = paint.Painter(d, t, "x", "")
        v, b, front = creases.flat(p.s.X)
        high = torch.where(front > .55, (creases.fine.points(cu(p.s.X))[v] * b).sum(2)[..., 2], cu(-9.))
        p.creases = cu(TRUE), cu(amount[t] * deep), high
        suns[t] = []
        for i in range(p.s.N):
            to = np.array([rng.uniform(-1, 1), rng.uniform(.2, 1.4), .8])
            a = (D @ cu(to / np.linalg.norm(to))).clamp_min(0) ** 12
            suns[t].append((paint.Blockers(cu(p.P2[i]), p.fc0, D), (.3 / len(D) + a / a.sum())[:, None].repeat(1, 3) * 2.2))
            im = p.draw(i, (0, 0, 512), 1024, torch.zeros(16, 3, device="cuda"), ss=1, sun=suns[t][-1])
            im = cv2.GaussianBlur(im.astype(np.float32), (0, 0), .8) + rng.normal(0, 3, im.shape)
            if i in SMEARED[t]:
                im = cv2.GaussianBlur(im, (0, 0), 2. / p.s.mm("L")[i] * im.shape[0] / 512)
            cv2.imwrite(str(p.s.sub / "head" / "crops" / p.s.names[i]), np.clip(im, 0, 255).astype(np.uint8))
        p.creases = None
        p.sun = lambda i, im=None, t=t: suns[t][i]
        S[t] = creases.Shots(p, [], S["fit"].usual if S else None)
        Z[t], base = creases.expressions(p.s, np.load(H / f"eyestate_{t}.npz"), base)
    high = {t: cu(up[t] * 3).to(Z[t].dtype) for t in n}
    L, a, W, rest = creases.learn(S["fit"], Z["fit"], high["fit"], steps=300)
    b = creases.read(S["held"], L, W, Z["held"], rest, a, high["held"])
    lines = lambda h: h - creases.blur(h, creases.COARSE)
    out = {}
    for t, got in (("fit", a), ("held", b)):
        out[t] = lines(creases.heights(L, got)), lines(torch.einsum("nk,khw->nhw", cu(amount[t] * deep).float(), cu(TRUE).float()))
    return out, (S["fit"].w > 0).sum(0) > 5


PART = sys.argv[1:] or ["shapes", "lines", "none"]
if "shapes" in PART:
    spots = sum(np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 1.) for x, y in ((-30, 45), (12, 30), (25, 50)))
    both = creases.line_like(cu(np.stack([-TRUE.sum(0), spots * .3])).float())
    check("lines taken for specks, share lost", 1 - float(both[0][cu(np.abs(TRUE).max(0)) > .15].mean()), .15)
    check("specks taken for lines, share kept", float(both[1][cu(spots) > .5].mean()), .1)
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    out, seen = run(d, 1.) if "lines" in PART else ({}, None)
    zone = torch.tensor(np.abs(TRUE).max(0) > .03, device="cuda") & (seen if out else True)
    for t, (got, want) in out.items():
        g, w = got[:, zone], want[:, zone]
        like = float((g * w).sum() / (g.norm() * w.norm()))
        check(f"{t}: lines unlike the true ones (0 to 1)", 1 - like, .3)
        check(f"{t}: how deep they are, times off", abs(np.log2(size := float((g * w).sum() / (w * w).sum()))), .7)
        like = torch.nn.functional.cosine_similarity(g, w, dim=1)
        deep = w.abs().amax(1) > .1
        for i in SMEARED[t]:
            if t == "held" and deep[i]:
                check(f"{t}: the same in smeared photo {i}, from the expression", 1 - float(like[i]), .4)
                check(f"{t}: how deep there, times off", abs(np.log2(max(float((g[i] * w[i]).sum() / (w[i] * w[i]).sum()), 1e-3))), 1.)
        still = w.abs().amax(1) < .05
        if still.any():
            check(f"{t}: depth where there is none, mm", float(g[still].abs().mean()), .03)
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    if "none" in PART:
        out, seen = run(d, 0.)
        check("depth on a face without lines, mm", max(float(g[:, seen].abs().mean()) for g, _ in out.values()), .01)
done("creases")
