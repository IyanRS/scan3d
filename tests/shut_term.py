"""Checks that eyes taken for the wrong side of shut are set right (scan3d/face/eyelook.py, reopened): shut eyes whose landmarks make them
a slit must close, and narrow eyes whose landmarks make them shut must open; wide eyes stay as they are.

    python tests/shut_term.py
"""
import tempfile

import numpy as np
import torch

from face_made_up import MP, Model, check, done, heads, save
from scan3d.face import eyelook, paint
from scan3d.face.common import cu
from scan3d.face.lids import Rig

rng = np.random.default_rng(8)
M = Model(MP)
n = 15
E = heads(M, rng.uniform(-22, 22, n), seed=8, scale=2000.)
kind = np.arange(n) % 3                                       # 0 shut, 1 narrow, 2 wide
# mm between the lids: in truth, by the landmarks. Those of shut eyes were never seen more than 2.6 apart, with something lying over the eye;
# whatever read 3 or more was open
WANT, TOLD = np.array([-.5, 4., 8.]), np.array([2.6, 1.5, 8.])
look = eyelook.start()
for k, v in enumerate(([.01, .06, .05, .4], [.009, .04, .03, .3], [.008, .02, .015, .25])):
    look["rad"][:, k] = np.log(np.interp(eyelook.RAD, [.33, .45, .92, 1.08], v))
with tempfile.TemporaryDirectory() as d:
    H = save(d, "fit", E)
    np.savez(H / "eyegaze_fit.npz", gaze=np.zeros((n, 2)), conf=np.ones(n), eyes=np.stack([kind > 0] * 2, 1))
    np.savez(H / "eyecal.npz", mm=5.8, apart=0.)
    np.savez(H / "eyecolour.npz", **look)
    np.savez(H / "skin_x.npz", log=np.full((64, 64, 3), np.log([.35, .22, .16]), np.float16))
    rig = Rig(E["X"])

    def lids(mm):
        """Settings that leave eyes open by mm (n,), three quarters of it done by the upper lid."""
        c = {}
        for e in "LR":
            g = (rig.line(e, "U", 0.) - rig.line(e, "L", 0.)) * 13.3
            c[e] = np.zeros((n, 2, 4))
            c[e][:, 0, 0], c[e][:, 1, 0] = .75 * (1 - mm / g), .25 * (1 - mm / g)
        return c

    true, told = lids(WANT[kind]), lids(TOLD[kind] + rng.normal(0, .15, n))
    np.savez(H / "eyelids_fit.npz", **true, okL=np.ones((n, 2), bool), okR=np.ones((n, 2), bool))
    p = paint.Painter(d, "fit", "x", "")
    for i in range(n):
        x = p.draw(i, (0, 0, 512), 768, torch.zeros(16, 3, device="cuda"), ss=1)
        x = np.clip(x + rng.normal(0, 2, x.shape), 0, 255).astype(np.uint8)
        paint.cv2.imwrite(str(p.s.sub / "head" / "crops" / p.s.names[i]), x)
    use = [(i, e) for i in range(n) for e in "LR"]
    p.set_lids(told)
    looked_at = (p.shut | p.narrow)[kind == 0].mean()          # without an iris only these are lined up with their photo at all
    p.set_lids(true)
    P = eyelook.Patches(p, use, told)
    _, c, _, _, _ = eyelook.line_up(P, look, free=False)
gap = lambda c, i, e: float((lambda u, l: (u - l)[0, 0] * 13.3)(*p.rig.lines(e, c[None], np.zeros(1))))
now, was, right = (np.array([gap(f(k, i, e), i, e) for k, (i, e) in enumerate(use)]) for f in
    (lambda k, i, e: c[k], lambda k, i, e: told[e][i], lambda k, i, e: true[e][i]))
of = kind[[i for i, _ in use]]
for k, t in enumerate(("shut", "narrow", "wide")):
    print(f"{t}: {np.median(right[of == k]):.1f} mm open, "
        f"by the landmarks {np.median(was[of == k]):.1f}, found {np.median(now[of == k]):.1f}")
check("shut eyes that are looked at, share", looked_at, .95, least=True)
check("shut eyes left as a slit, share", (now[of == 0] > p.rig.closed).mean(), .1)
check("narrow eyes left shut, share", (now[of == 1] < p.rig.closed).mean(), .25)         # one of ten when this was written
check("narrow eyes, opening off, mm", np.median(np.abs(now - right)[of == 1]), 1.)
check("wide eyes, opening off, mm", np.median(np.abs(now - right)[of == 2]), .8)
done("shut")
