"""Checks the look of the eyes (scan3d/face/eyelook.py): eyes are drawn with a known look, known lids and known gaze; starting from lids
and gaze that are off by as much as landmarks are, and from no look at all, the same must come out again.

    python tests/eyelook_term.py
"""
import tempfile

import numpy as np
import torch

from face_made_up import MP, Model, check, done, heads, save
from scan3d.face import eyelook, paint
from scan3d.face.common import cu

rng = np.random.default_rng(3)
M = Model(MP)
n = 26
E = heads(M, rng.uniform(-28, 28, n), seed=3, scale=2000.)
true = np.radians(np.c_[rng.uniform(-22, 22, n), rng.uniform(-10, 10, n)])
SD = np.array([.05, .03, .03, .02])
lids = {e: rng.normal(0, 1, (n, 2, 4)) * SD for e in "LR"}
look = eyelook.start()
for k, v in enumerate(([.01, .06, .05, .4], [.009, .04, .03, .3], [.008, .02, .015, .25])):
    look["rad"][:, k] = np.log(np.interp(eyelook.RAD, [.33, .45, .92, 1.08], v))
look["dark"][:7] = np.interp(eyelook.UNDER[:7], [0, 3], [-1., 0])
near = np.maximum(eyelook.AWAY, 1.1)                       # nearer the edge than photos show, a lash line is as dark as it gets
look["upper"] += (-1.1 * np.exp(-(near - 1.1) / 1.2) - .35 * np.exp(-((eyelook.AWAY - 4.8) / 1.) ** 2))[:, None, None, None]
look["lower"] += (-.5 * np.exp(-(near - 1.1) / 1.2))[:, None, None, None]
with tempfile.TemporaryDirectory() as d:
    H = save(d, "fit", E)
    np.savez(H / "eyelids_fit.npz", **lids)
    np.savez(H / "eyegaze_fit.npz", gaze=true, conf=np.ones(n), eyes=np.ones((n, 2), bool))
    np.savez(H / "eyecal.npz", mm=5.8, apart=0.)
    np.savez(H / "eyecolour.npz", **look)
    np.savez(H / "skin_x.npz", log=np.full((64, 64, 3), np.log([.35, .22, .16]), np.float16))
    p = paint.Painter(d, "fit", "x", "")
    s = p.s
    for i in range(n):
        light = cu(rng.normal(0, .1, (16, 3)) * np.r_[1, np.full(3, 1.5), np.full(12, .2)][:, None])
        x = p.draw(i, (0, 0, 512), 768, light, ss=1)
        x = np.clip(x + rng.normal(0, 2, x.shape), 0, 255).astype(np.uint8)
        paint.cv2.imwrite(str(s.sub / "head" / "crops" / s.names[i]), x)
    p = paint.Painter(d, "fit", "x", "")
    use = [(i, e) for i in range(n) for e in "LR" if s.face(e)[i] > .6]
    line = lambda c, e: np.stack(p.rig.lines(e, c, np.linspace(*p.rig.e[e]["span"], 9)[1:-1]), 1) * p.rig.e[e]["r0"] * 1e3
    # landmarks that follow the lashes: about 1 mm above the upper edge and below the lower one, in every eye, on top of what is random
    ALL = np.array([[-.1, .02, 0, 0], [-.1, 0, 0, 0]])
    c0 = {e: lids[e] + ALL * np.array([1, m, 1, m]) + rng.normal(0, 1, (n, 2, 4)) * SD * 1.8 for e, m in (("L", 1), ("R", -1))}
    p.gaze = true + rng.normal(0, np.radians(3), true.shape)
    P = eyelook.Patches(p, use, c0)
    got, c, gz, shift, _ = eyelook.line_up(P, eyelook.start(), free=True)
    # the same eyes with their photos held where they are: every iris must come to lie where its photo has it
    turned = cu(np.stack([s.R[i] for i, _ in use]))

    def irises(gz, turn):
        """mm (n,2) to the right and down of the middle of the eyeball."""
        P.turn = turn
        return torch.einsum("nij,nj->ni", turned, P.looks(cu(gz)))[:, :2] * P.r[:, :1] * 1e3
    found, clear = (cu(v) for v in eyelook.discs(P, c, gz))
    _, c_, gz_, still, _ = eyelook.line_up(P, got, steps=150, known=got["rad"], still=eyelook.settled(P, c, gz, shift))
    placed = irises(gz_, P.turn)
    truth = irises(true[P.shot], torch.zeros_like(P.turn))
    apart = (placed - truth).norm(dim=1)
    alone = float((found - truth).norm(dim=1)[clear > .5].median())
    print(f"{int((clear > .5).sum())} of {len(use)} irises found by themselves, {alone:.2f} mm off; as drawn "
        f"{float(apart.median()):.2f} mm off, "
        f"worst tenth {float(apart.quantile(.9)):.2f}; photos moved {np.abs(still).max():.2f}")
    # the eyeball's own colours, with lamps mirrored in every iris, every other photo blurred, and an iris first taken for too small
    I = P.I.exp()
    o, y, x = P.pix
    lamp = (P.on_ball(cu(c), cu(gz))[0] < .9) & (P.part < 0) & torch.tensor(rng.random(len(o)) < .15, device="cuda")
    I[o[lamp], y[lamp], x[lamp]] = .9
    for k in range(0, len(use), 2):
        I[k] = cu(paint.cv2.GaussianBlur(I[k].cpu().numpy(), (0, 0), 3))
    P.I = I.log()
    P.sharp = P.contrast()
    p.iris *= .92
    own, size = eyelook.own_colours(P, c, gz, shift)
# where they fall in the picture is what counts: a photo moved down by a bit and lids raised by as much is the same picture
none = np.zeros((len(use), 2))
one = lambda a, m, i, e: np.abs(line(a[None], e) - m[1] - line(lids[e][i:i + 1], e)).mean()
off = lambda a, m: np.median([one(a[k], m[k], i, e) for k, (i, e) in enumerate(use)])


def g(a, m):
    m = np.array([m[P.of.cpu().numpy() == k].mean(0) for k in range(len(P.shot))])
    r = np.stack([(a - true[P.shot])[:, 0] + m[:, 0] / 12.5, (a - true[P.shot])[:, 1] - m[:, 1] / 12.5], 1)
    return np.degrees(np.median(np.linalg.norm(r, axis=1)))


lid0, lid1 = off([c0[e][i] for i, e in use], none), off(c, shift)
print(f"{len(use)} eyes; lids off by {lid0:.2f} mm at the start and {lid1:.2f} after; "
    f"gaze {g(p.gaze[P.shot], none):.1f} and {g(gz, shift):.1f} degrees")
check("lid edges off, mm", lid1, .36)                    # .29 to .33 from run to run
check("lid edges, share of the first error left", lid1 / lid0, .7)
check("gaze off, degrees", g(gz, shift), 1.5)
lum = lambda v: np.asarray(v).mean(-1)
rad = np.abs(lum(got["rad"]) - lum(look["rad"]))
check("colour of pupil, iris and white, log", np.median(rad[[0, 1, 4, 5, 8]]), .3)
# (the light itself is only known to about 0.2 here, the same for all three)
for t, k in (("iris", 4), ("white", 8)):
    check(f"{t} in spite of lamps and blur, log", np.abs(own[k] - look["rad"][k]).max(), .35)
check("size of the iris, share off", abs(size * .92 - 1), .05)
# a little too much is found, .3 to .5 mm of 1: the inside of a lid hides some of the eye too
check("landmarks off alike in every eye, share not seen through", np.abs(got["edge"][:, 0] / -ALL[:, 0] - 1).max(), .6)
mid = lambda t: t[:, 5:8, 1].mean((1, 2))
check("lash line and fold on the upper lid, log", np.abs(mid(got["upper"]) - mid(look["upper"])).max(), .35)
low = np.abs(mid(got["lower"]) - mid(look["lower"]))
check("lower lid from a mm of its edge on, log", low[1:].max(), .2)
check("its rim, less than a pixel wide in most photos, log", low[0], .5)          # .31 on the head model's own mesh, .42 on the finer one
check("irises with photos held still, mm off", float(apart.median()), .35)
check("irises found by themselves, share", float((clear > .5).float().mean()), .5, True)
done("eyelook")
