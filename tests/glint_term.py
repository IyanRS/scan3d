"""Checks the lamps read off the eyes (scan3d/face/glint.py): eyes are drawn with one or two lamps of known direction, or none, blurred and
noisy, and the lamps must be found again; whites, lids and skin beside the iris must not be taken for lamps.

    python tests/glint_term.py
"""
import tempfile

import numpy as np

from face_made_up import MP, Model, check, done, heads, save
from scan3d.face import eyelook, glint, paint
from scan3d.face.common import cu

rng = np.random.default_rng(4)
M = Model(MP)
n = 24
E = heads(M, rng.uniform(-28, 28, n), seed=4, scale=2000.)
gaze = np.radians(np.c_[rng.uniform(-18, 18, n), rng.uniform(-10, 10, n)])
look = eyelook.start()
for k, v in enumerate(([.03, .04, .3], [.015, .02, .22], [.01, .012, .18])):
    look["rad"][:, k] = np.log(np.interp(eyelook.RAD, [.33, .92, 1.08], v))
with tempfile.TemporaryDirectory() as d:
    H = save(d, "fit", E)
    np.savez(H / "eyelids_fit.npz", **{e: np.zeros((n, 2, 4)) for e in "LR"})
    np.savez(H / "eyegaze_fit.npz", gaze=gaze, conf=np.ones(n), eyes=np.ones((n, 2), bool))
    np.savez(H / "eyecal.npz", mm=5.6, apart=0.)
    np.savez(H / "eyecolour.npz", **look)
    np.savez(H / "skin_x.npz", log=np.full((64, 64, 3), np.log([.35, .22, .16]), np.float16))
    p = paint.Painter(d, "fit", "x", "")
    s = p.s
    many = np.arange(n) % 3                          # none, one and two lamps in turn
    lamp = np.zeros((n, 2, glint.MOST, 3))
    area = np.zeros((n, 2, glint.MOST))
    for i in range(n):
        for l in range(many[i]):                     # beside the camera, never two in one place
            lamp[i, :, l] = glint.unit(np.array([(.45, -.45)[l] + rng.uniform(-.2, .2), rng.uniform(-.5, .1), -1]))
            area[i, :, l] = rng.uniform(.5, 1.2)
    p.lamps = dict(lamp=lamp, area=area, rgb=np.full((n, 2, glint.MOST, 3), .5))
    for i in range(n):
        light = cu(rng.normal(0, .1, (16, 3)) * np.r_[1, np.full(3, 1.5), np.full(12, .2)][:, None])
        x = paint.cv2.GaussianBlur(p.draw(i, (0, 0, 512), 768, light, ss=1), (0, 0), 1.)
        paint.cv2.imwrite(str(s.sub / "head" / "crops" / s.names[i]), np.clip(x + rng.normal(0, 2, x.shape), 0, 255).astype(np.uint8))
    got = glint.read(p)
    turn, off, extra, found, shown = [], [], 0, 0, 0
    for i, j in np.argwhere(~np.isnan(got["area"][..., 0])):
        e, at = "LR"[j], got["at"][i, j][got["area"][i, j] > 0]
        true = [glint.shows_at(p, i, e, lamp[i, j, l]) for l in range(many[i])]
        near = [min((np.linalg.norm(a - t) for t in true), default=9e9) * s.mm(e)[i] for a in at]
        extra += sum(v > .8 for v in near)
        for l, t in enumerate(true):
            _, _, du, dl = p.ball_maps(i, e, p.C2[i, slice(*paint.BALL[e])].mean(0), *np.meshgrid(t[:1], t[1:]))
            if min(du.item(), dl.item()) < 1:        # hidden or cut by a lid
                continue
            shown += 1
            m = np.linalg.norm(at - t, axis=1) * s.mm(e)[i] if len(at) else np.array([9.])
            if m.min() < .8:
                found += 1
                off.append(m.min())
                turn.append(np.degrees(np.arccos(np.clip(got["lamp"][i, j, m.argmin()] @ lamp[i, j, l], -1, 1))))
print(f"{shown} lamps show, {found} found, {extra} that are none")
check("lamps missed, share", 1 - found / shown, .15)
check("found where there is none, share of those that show", extra / shown, .05)
check("spot off, mm", np.median(off), .15)
check("direction off, degrees", np.median(turn), 4)
done("glint")
