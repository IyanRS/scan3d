"""Checks the fold of the upper lid (scan3d/face/fold.py): lids are drawn with a fold of known place and profile that slides as the eye
opens and lies a bit differently in every photo; it must be found again from the photos alone, although the skin map only has a smear.

    python tests/fold_term.py
"""
import tempfile

import numpy as np
import torch

from face_made_up import MP, Model, check, done, heads, save
from scan3d.face import eyelook, fold, paint
from scan3d.face.common import cu

rng = np.random.default_rng(5)
M = Model(MP)
n = 14
E = heads(M, rng.uniform(-25, 25, n), seed=5, scale=2300.)
lids = {e: np.zeros((n, 2, 4)) for e in "LR"}
for e in "LR":
    lids[e][:, 0, 0] = np.linspace(-.25, .5, n)[rng.permutation(n)]
WHERE, SLIDE = np.array([[5.2, 5.8, 6., 5.9, 5.6], [4.6, 5.0, 5.2, 5.1, 4.8]]), -.6
true = eyelook.start()
true["fold"] = np.zeros((len(fold.ACROSS), len(fold.ALONG), len(fold.OPEN), 4))
true["fold"][..., :3] = -.7 * np.exp(-(fold.ACROSS / .4) ** 2)[:, None, None, None]
true["fold"][..., 3] = .35 * np.exp(-((fold.ACROSS - 1.) / .8) ** 2)[:, None, None]
true["where"], true["slide"] = WHERE, np.array(SLIDE)
slip = {e: np.stack([rng.normal(0, .35, n), rng.normal(0, .4, n), np.zeros(n)], 1) for e in "LR"}
with tempfile.TemporaryDirectory() as d:
    H = save(d, "fit", E)
    put = lambda f: np.savez(H / "eyelids_fit.npz", **lids, okL=np.ones((n, 2), bool), okR=np.ones((n, 2), bool),
        **{"fold" + e: f[e] for e in "LR"})
    put(slip)
    np.savez(H / "eyegaze_fit.npz", gaze=np.zeros((n, 2)), conf=np.ones(n), eyes=np.ones((n, 2), bool))
    np.savez(H / "eyecal.npz", mm=5.8, apart=0.)
    np.savez(H / "skin_x.npz", log=np.full((64, 64, 3), np.log([.35, .22, .16]), np.float16))
    np.savez(H / "eyecolour.npz", **true)
    p = paint.Painter(d, "fit", "x", "")
    s = p.s
    D = paint.sphere()
    suns = []
    for i in range(n):
        # a lamp somewhere above or beside, and some light from everywhere
        to = np.array([rng.uniform(-.8, .8), rng.uniform(-.2, 1.), 1.])
        a = (D @ cu(to / np.linalg.norm(to))).clamp_min(0) ** 12
        x = (.25 / len(D) + a / a.sum())[:, None].repeat(1, 3) * 2.2
        suns.append((paint.Blockers(cu(p.P2[i]), p.fc0, D), x))
        im = p.draw(i, (0, 0, 512), 1024, torch.zeros(16, 3, device="cuda"), ss=1, sun=suns[-1])
        im = np.clip(im + rng.normal(0, 3, im.shape), 0, 255).astype(np.uint8)
        paint.cv2.imwrite(str(s.sub / "head" / "crops" / s.names[i]), im)
    np.savez(H / "eyecolour.npz", **eyelook.start())
    put({e: np.zeros((n, 3)) for e in "LR"})
    p = paint.Painter(d, "fit", "x", "")
    p.sun = lambda i, im=None: suns[i]
    look, got = fold.learn(p, eyelook.start(), "fit", free=True)
    use = fold.seen(p)
    # an unseen photo is only told where the fold lies in it
    _, again = fold.learn(p, look, "held", free=False)
al = np.linspace(-.8, .8, 9)
line = lambda look, sl, e, i: np.interp(al, fold.ALONG, look["where"]["LR".index(e)]) \
    + sl[e][i, 0] + sl[e][i, 1] * al + sl[e][i, 2] * (al * al - .33)
o = {(i, e): float((lambda u, l: (u - l)[0] * 13.3)(*p.rig.lines(e, p.lids[e][i:i + 1], np.zeros(1)))[0]) for i, e in use}
off = lambda look, sl: np.median([np.abs(line(look, sl, e, i) + float(look["slide"]) * (o[i, e] - 6) / 4 - line(true, slip, e, i)
    - SLIDE * (o[i, e] - 6) / 4).mean() for i, e in use])
print(f"{len(use)} lids, eyes open {min(o.values()):.1f} to {max(o.values()):.1f} mm")
check("fold off its place, mm", off(look, got), .25)
check("the same in photos not learned from, mm", off(look, again), .25)
mid = look["fold"][:, 1:4].mean((1, 2))
check("darkness of the line, log, off", abs(mid[4:7, :3].mean() - true["fold"][4:7, 0, 0, :3].mean()), .2)
wide = np.interp(np.arange(-3, 3.1, .1), fold.ACROSS, mid[:, :3].mean(-1))
check("width of the line, mm", (wide < wide.min() / 2).sum() * .1, 1.2)
check("tilt above it like the true one", np.corrcoef(mid[:, 3], true["fold"][:, 0, 0, 3])[0, 1], .6, least=True)
done("fold")
