"""Checks the drawing of eyes and mouth (scan3d/face/paint.py): what a closed and an open mouth show, light read back from a drawing,
and the mouth's colours learned back from pictures drawn with known ones.

    python tests/facepaint_term.py
"""
import tempfile

import numpy as np

from face_made_up import EPS, MP, Model, check, done, heads, save
from scan3d.face import mouth_parts as mp
from scan3d.face import eyelook, mouth_place, paint, teeth_fit
from scan3d.face.common import cu

rng = np.random.default_rng(5)
M = Model(MP)
n = 9
jaw = np.r_[0, rng.uniform(12, 26, n - 1)]
E = heads(M, rng.uniform(-30, 30, n), jaw, seed=5)
with tempfile.TemporaryDirectory() as d:
    for tag in ("fit", "held"):
        H = save(d, tag, E)
        np.savez(H / f"eyelids_{tag}.npz", L=np.zeros((n, 2, 4)), R=np.zeros((n, 2, 4)))
        np.savez(H / f"eyegaze_{tag}.npz", gaze=np.zeros((n, 2)), conf=np.ones(n), eyes=np.ones((n, 2), bool))
    np.savez(H / "eyecal.npz", mm=5.8, apart=0.)
    white, iris, dark = np.log(np.array([[.45, .4, .37], [.05, .03, .02], [.01, .01, .01]]) + EPS)
    look = eyelook.start()
    for k in range(3):
        look["rad"][:, k] = np.interp(eyelook.RAD, [.4, .45, .95, 1.05], [dark[k], iris[k], iris[k], white[k]])
    np.savez(H / "eyecolour.npz", **look)
    np.savez(H / "skin_x.npz", log=np.full((64, 64, 3), np.log([.35, .22, .16]), np.float16))
    np.savez(H / "mouthfit.npz", turn_fit=np.zeros((n, 3)), turn_held=np.zeros((n, 3)))
    p0 = mp.START.copy()
    p0[2] = -2
    z = dict(p=p0, d=np.zeros((28, 11)), g=np.zeros(2))
    np.savez(H / "teethfit.npz", **z, **{k + t: v for t in ("fit", "held") for k, v in (("x_", np.zeros((1, 12))), ("ids_", np.zeros(1, int)))})
    coef = np.zeros((10, 3))
    coef[:5] = np.log(np.array([[.5, .45, .36], [.3, .12, .1], [.3, .13, .11], [.28, .12, .1], [.03, .012, .01]]) + EPS)
    coef[5:8] = [[.35] * 3, [.5] * 3, [.3] * 3]
    coef[8:] = [[-.2] * 3, [-.1] * 3]
    np.savez(H / "mouthcolour.npz", coef=coef)
    p = paint.Mouth(d, "fit", "x", "")
    s = p.s
    shown = [int((p.mouth(i, p.mbox(i), 200)[0] >= 0).sum()) for i in range(n)]
    check("mouth showing between closed lips, pixels of 40000", shown[0], 60)
    check("mouth showing when open, pixels of 40000", min(shown[1:]), 1500, least=True)
    kinds = [set(np.unique(p.mouth(i, p.mbox(i), 200)[0].cpu().numpy())) for i in range(1, n)]
    check("open mouths that show teeth", np.mean([0 in k for k in kinds]), .95, least=True)

    # photographs in known light; the same light must come out of them
    light = cu(rng.normal(0, .1, (n, 16, 3)) * np.r_[1, np.full(3, 1.5), np.full(12, .2)][None, :, None])
    off = []
    lab = np.zeros((n, 512, 512), np.uint8)
    for i in range(n):
        x = p.paint(i, (-.5, -.5, 512), 768, light[i], ss=2)
        paint.cv2.imwrite(str(s.sub / "head" / "crops" / s.names[i]), x)
        kind, _, _, W, _, _ = p.mouth(i, (-.5, -.5, 512), 512)
        kind, W = kind.cpu().numpy(), W.cpu().numpy()
        lab[i] = np.where(kind == 0, np.where(W < 14, 27, 26), np.where(kind >= 1, 28, 0))
        nr = p.layers(i, (-.5, -.5, 512), 128)
        B = paint.Pixels.shading_basis(nr[1])[nr[2] & ~nr[3]]
        off.append(float((B @ (p.light(i) - light[i])).abs().median()))
    check("light found again, log", np.median(off), .06)
    np.savez(H / "mouthlabels_fit.npz", lab=lab, shut=np.zeros(n, bool))
    paint.learn_mouth(d, "x", "")
    got = np.load(H / "mouthcolour.npz")["coef"]
    # what counts is the colour that is drawn: compare it where the mouth shows
    e = {0: [], 2: [], 4: []}
    for i in range(1, n):
        kind, _, back, W, opn, _ = p.mouth(i, p.mbox(i), 160)
        B = p.basis(kind, back, p.shade_in(i, opn, 160, p.mbox(i)), W)
        diff = (B @ (cu(got) - cu(coef))).mean(2)
        for k in e:
            if (kind == k).sum() > 50:
                e[k].append(float(diff[kind == k].abs().median()))
    # someone who never opens their mouth still gets one: average teeth in usual colours
    for tag in ("fit", "held"):
        np.savez(H / f"mouthlabels_{tag}.npz", lab=np.zeros((n, 512, 512), np.uint8), shut=np.ones(n, bool))
    [(H / f"{f}.npz").unlink() for f in ("mouthfit", "teethfit", "mouthcolour")]
    mouth_place.place_mouth(d)
    teeth_fit.fit_teeth(d)
    paint.learn_mouth(d, "x", "")
    p = paint.Mouth(d, "held", "x", "")
    shown = p.paint(1, p.mbox(1), 200, light[1])
    check("a mouth never seen open can still be drawn open, light and dark parts, grey levels", float(np.ptp(shown)), 40, least=True)
for k, t, lim in ((0, "teeth", .15), (2, "tongue", .3), (4, "the dark behind", .3)):
    if e[k]:
        check(f"colour of {t} learned back, log", np.median(e[k]), lim)
done("facepaint")
