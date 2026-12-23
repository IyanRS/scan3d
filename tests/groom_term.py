"""Checks the hair (scan3d/face/groom.py): a head is drawn with hair of known outline, height, direction and colour, and a moustache that
the skin map has as paint; all of it must be found from the photos, and the skin left clean.

    python tests/groom_term.py
"""
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from face_made_up import MP, Model, check, done, heads, save
from scan3d.face import fine, groom, paint
from scan3d.face.common import BALL, cu
from scan3d.sapiens import CLASSES

rng = np.random.default_rng(4)
M = Model(MP)
SKIN, HAIR, LIP = np.array([.35, .22, .16]), np.array([.05, .035, .025]), np.array([.03, .02, .015])
HIGH, TURN = 9., 35.
sets = {"fit": np.linspace(-80, 80, 10), "held": np.array([-50., 25.])}
E = {t: heads(M, y, jaw=np.where(np.arange(len(y)) % 2, 14., 0.), seed=k, scale=1700.) for k, (t, y) in enumerate(sets.items())}
for e in E.values():
    e["names"] = np.array([f"{len(e['names'])}_{n}" for n in e["names"]])
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    d = Path(d)
    for t in E:
        H = save(d, t, E[t])
        np.savez(H / f"eyelids_{t}.npz", **{e: np.zeros((len(E[t]["names"]), 2, 4)) for e in "LR"})
    names = np.concatenate([e["names"] for e in E.values()])
    np.savez(H / "crop_skin.npz", names=names, skin=np.ones((len(names), 512, 512), bool))
    np.savez(H / "crop_kp.npz", names=names, kp=np.zeros((len(names), 308, 3)), noise=np.ones((len(names), 308)))
    np.savez(H / "skin_x.npz", log=np.full((512, 512, 3), np.log(SKIN), np.float16))
    p = paint.Painter(d, "fit", "x", "")
    X = p.s.X
    mid = (X[slice(*BALL["L"])].mean(0) + X[slice(*BALL["R"])].mean(0)) / 2
    lip = np.median((X[torch.cat(M.lips).cpu().numpy()] - mid)[:, 1]) * 1e3
    skin, V = ~p.isey.cpu().numpy(), fine.points(X)
    A = groom.Spots(p, np.flatnonzero(skin))
    q = (A.Q - mid) * 1e3
    hair = q[:, 1] > np.interp(q[:, 2], [-95, -60, -10, 30], [-20, 25, 58, 62])
    flat = lambda S, v: groom.unit(v - (v * S.n).sum(1, keepdims=True) * S.n)
    way = flat(A, np.tile(groom.unit(groom.BACK), (len(A.Q), 1)))
    a = np.radians(TURN)
    way = way * np.cos(a) + np.cross(A.n, way) * np.sin(a)
    inside = A.inside(hair)
    g = dict(dense=hair.astype(float), inside=inside, high=np.full(len(q), HIGH), way=way, kind=groom.HEAD,
        long=40 * np.clip(.3 + inside / 25, .15, 1))
    B = groom.Spots(p, np.flatnonzero(skin & ((V[p.fc.cpu().numpy()].mean(1) - mid)[:, 2] > -.075)))
    u = (B.Q - mid) * 1e3
    lash = (np.abs(u[:, 0]) < 24) & (u[:, 1] < lip + 17) & (u[:, 1] > lip + 5) & (u[:, 2] > -30)
    w = dict(dense=lash.astype(float), inside=B.inside(lash), high=np.full(len(u), 3.), long=np.full(len(u), 6.), kind=groom.FACE,
        way=flat(B, np.tile([0., -1., 0.], (len(u), 1))), skin=np.tile(np.log(LIP), (len(u), 1)), share=lash.astype(float))
    painted = groom.bare(p, np.full((1024, 1024, 3), np.log(SKIN), np.float32), [(B, {**w, "inside": w["inside"] - 4})])
    true = groom.Hair([(A, g, groom.grow(A, g, .3), HAIR), (B, w, groom.grow(B, w, .3), LIP)])
    true.paint([HAIR, LIP], .5)
    D, label, skin = paint.sphere(), [], []
    for t in E:
        p = paint.Painter(d, t, "x", "")
        for i in range(p.s.N):
            to = np.array([rng.uniform(-.8, .8), rng.uniform(0, 1.), 1.])
            x = (D @ cu(to / np.linalg.norm(to))).clamp_min(0) ** 8
            sun = paint.Blockers(cu(p.P2[i]), p.fc0, D), (.5 / len(D) + x / x.sum())[:, None].repeat(1, 3) * 2.
            x = p.draw(i, (0, 0, 512), 768, torch.zeros(16, 3, device="cuda"), ss=1, sun=sun)
            x = true.draw(p, i, (0, 0, 512), 768, x, sun, ss=2)
            cv2.imwrite(str(d / "head" / "crops" / p.s.names[i]), np.clip(x + rng.normal(0, 2, x.shape), 0, 255).astype(np.uint8))
            r, *_ = true.cast(p, i, (0, 0, 512), 512, true.posed(p, i)[0])
            r = r[0, ..., 3].long().cpu().numpy() - 1
            k = (r - len(p.fc)).clip(0) // (2 * groom.STEPS)
            head = (r >= len(p.fc)) & (k < len(true.parts[0][2][0]))
            label.append(np.where(head, CLASSES.index("Hair"), np.where(r >= 0, CLASSES.index("Face_Neck"), 0)).astype(np.uint8))
            skin.append((r >= 0) & (r < len(p.fc)))
    np.savez(H / "crop_soft.npz", names=names, label=np.array(label))
    np.savez(H / "crop_skin.npz", names=names, skin=np.array(skin))
    np.savez(H / "skin_x.npz", log=painted.astype(np.float16))
    groom.make(d, "x", "", shots=10)
    h, tex = groom.load(H)
    R = groom.hair_score(d, "x")
(S, G, _, c), (Sf, Gf, _, cf) = h.parts
i = A.tree.query(S.Q)[1]
got = G["inside"] > 0
seen = G["seen"]
check("hair where it grows, overlap", (got & hair[i])[seen].sum() / (got | hair[i])[seen].sum(), .9, True)
k = seen & got & (inside[i] > 14) & (G["inside"] > 14)
check("its height, mm off", abs(np.median(G["high"][k]) - HIGH), 2.5)
off = lambda a, b: np.degrees(np.arccos(np.abs((a * b).sum(1)).clip(0, 1)))
check("its direction, median degrees off", np.median(off(G["way"][k], way[i][k])), 15)
# (.37 to .40 with other seeds and meshes: its colour is hard to tell from light)
check("its brightness, log", abs(np.log((c.mean() + h.shine * c.mean()) / (HAIR.mean() * 1.5))), .45)
j = B.tree.query(Sf.Q)[1]
got, dull = Gf["dense"] > .3, groom.FACE["shine"]
check("moustache where it grows, overlap", (got & lash[j]).sum() / (got | lash[j]).sum(), .75, True)
check("its brightness, log", abs(np.log(cf.mean() * (1 + h.shine * dull) / (LIP.mean() * (1 + .5 * dull)))), .5)
check("skin under it, log off", np.abs(Sf.colours(tex)[lash[j]] - np.log(SKIN)).mean(), .1)
check("outline in unseen photos, overlap", np.median(R[:, 0]), .8, True)
check("strands in unseen photos, degrees off", np.nanmedian(R[:, 1]), 20)
done("groom")
