"""Checks the moving eyelids (scan3d/face/lids.py) on made-up heads: lids set to known openings, landmarks read off them with
noise, and the settings found again from the landmarks alone.

    python tests/lids_term.py
"""
import tempfile

import numpy as np

from face_made_up import MP, Model, State, check, done, heads, landmarks, save
from scan3d.face.common import BALL, CURVE
from scan3d.face.lids import Rig, blinked, solve

rng = np.random.default_rng(0)
M = Model(MP)
n = 24
E = heads(M, rng.uniform(-35, 35, n), scale=1700.)
with tempfile.TemporaryDirectory() as d:
    save(d, "fit", E)
    s = State(d, "fit")
    rig = Rig(s.X)
    # each lid: share of closing, tilt, bend, twist; both eyes alike in closing, as in life
    own = {(e, p): np.r_[0, np.radians(rng.normal(0, 3, 3))] for e in "LR" for p in (0, 1)}
    c = {e: np.zeros((n, 2, 4)) for e in "LR"}
    shut = np.arange(n) < 5
    close = np.where(shut, .9, rng.uniform(-.3, .45, n))
    for e in "LR":
        for p in (0, 1):
            c[e][:, p] = own[e, p] + np.c_[close * (.85 if p == 0 else .15), np.radians(rng.normal(0, 1.5, (n, 3)))]
    P = rig.move(s.P, c)
    kp = landmarks(s, s.pix(s.cam(P)), .5, rng)
    s.kp, s.noise = kp, np.ones((n, 308))
    got, seen, _ = solve(s, rig)
    Q = rig.move(s.P, got)

for e in "LR":
    up, lo = CURVE[e]
    k = seen[e].all(1)
    check(f"{e}: eyes read", k.mean(), .9, least=True)
    gap = lambda V: np.linalg.norm(V[:, up[len(up) // 2]] - V[:, lo[len(lo) // 2]], axis=1) * 1e3
    before, after = np.abs(gap(s.P) - gap(P))[k], np.abs(gap(Q) - gap(P))[k]
    check(f"{e}: opening off, mm (still lids: {np.median(before):.1f})", np.median(after), .4)
    edge = np.linalg.norm((Q - P)[:, list(up) + list(lo)], axis=2)[k] * 1e3
    check(f"{e}: lid edge off, mm", np.median(edge), .4)
    # closed eyes stay as closed as they were, and no lid cuts into the eyeball
    a, b = BALL[e]
    check(f"{e}: nearly closed eyes, opening off at worst, mm", np.abs(gap(Q) - gap(P))[k & shut].max(), .3)
    ids = rig.e[e]["ids"]
    r = np.linalg.norm(Q[:, ids] - Q[:, a:b].mean(1)[:, None], axis=2)
    r0 = np.linalg.norm(s.P[:, ids] - s.P[:, a:b].mean(1)[:, None], axis=2)
    check(f"{e}: deepest any lid point sinks into the eyeball, mm", ((np.minimum(r0, rig.e[e]['r0']) - r) * 1e3).max(), .01)
# lids close together: a slit beside a shut eye is shut, beside an open one it is not
z = np.array([-.004, 0., .004])
gap = lambda c, e: ((rig.line(e, "U", z) + c[e][:, 0] @ rig.basis(e, 0, z).T) - (rig.line(e, "L", z) + c[e][:, 1] @ rig.basis(e, 1, z).T)
    ).mean(1) * 13.3
c = {e: np.zeros((3, 2, 4)) for e in "LR"}
for e, mm in (("L", (rig.near - 1, rig.near - 1, 7.)), ("R", (rig.near + 1, 7., rig.near + 1))):
    c[e][:, 0, 0] = 1 - np.array(mm) / gap(c, e)
b = blinked(rig, c)
check("a slit beside a shut eye stays open, mm", gap(b, "R")[0] - rig.near, 0)
check("other eyes moved, mm", max(np.abs(gap(b, "R") - gap(c, "R"))[1:].max(), np.abs(gap(b, "L") - gap(c, "L")).max()), 1e-6)
far = np.setdiff1d(np.arange(3931), np.r_[rig.e["L"]["ids"], rig.e["R"]["ids"]])
check("rest of the face moved, mm", np.abs(Q[:, far] - s.P[:, far]).max() * 1e3, 1e-9)
done("lids")
