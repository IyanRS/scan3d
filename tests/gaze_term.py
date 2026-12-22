"""Checks the reading of where the eyes look (scan3d/face/gaze.py): eyes with an iris of known size are painted looking in known
directions, blurred and made noisy, and read again.

    python tests/gaze_term.py
"""
import tempfile

import cv2
import numpy as np

from face_made_up import MP, Model, State, check, done, heads, landmarks, save
from scan3d.face.common import BALL, CURVE, enc
from scan3d.face.gaze import axis, gaze
from scan3d.face.lids import Rig

rng = np.random.default_rng(1)
M = Model(MP)
n, IRIS, APART = 12, 5.6, np.radians(8)
E = heads(M, rng.uniform(-30, 30, n), seed=1, scale=1700.)
true = np.radians(np.c_[rng.uniform(-25, 25, n), rng.uniform(-14, 14, n)])
with tempfile.TemporaryDirectory() as d:
    save(d, "fit", E)
    s = State(d, "fit")
    s.kp = landmarks(s, s.q, .3, rng)
    rig = Rig(s.X)
    ims = []
    k = 3                                                                # picture pixels per crop pixel
    for i in range(n):
        g = (np.arange(512 * k) + .5) / k - .5
        x = np.full((512 * k, 512 * k), .35)
        ray = np.stack([(g[None] - s.pp[i, 0]).repeat(len(g), 0) / s.f[i], (g[:, None] - s.pp[i, 1]).repeat(len(g), 1) / s.f[i], np.ones_like(x)], 2)
        ray /= np.linalg.norm(ray, axis=2, keepdims=True)
        for e in "LR":
            c, r0 = s.C[i, slice(*BALL[e])].mean(0), rig.e[e]["r0"]
            b = ray @ c
            D = b ** 2 - c @ c + r0 ** 2
            v = ((ray * (b - np.sqrt(np.maximum(D, 0)))[..., None] - c) / r0) @ s.R[i]
            an = np.arccos(np.clip(v @ axis(true[i, 0] + (APART / 2 if e == "L" else -APART / 2), true[i, 1]), -1, 1))
            lim = np.arcsin(IRIS / 1e3 / r0)
            eye = np.where(an < lim * .35, .01, np.where(an < lim, .05, .5))
            q = np.round((s.q[i] + .5)[list(CURVE[e][0]) + list(CURVE[e][1])[::-1]] * k * 16).astype(np.int32)
            m = np.zeros(x.shape, np.uint8)
            cv2.fillPoly(m, [q], 1, shift=4)
            x = np.where((m > 0) & (D > 0), eye, x)
        x = cv2.GaussianBlur(x, (0, 0), 1.6) + rng.normal(0, .012, x.shape)
        ims.append(np.repeat((enc(x.clip(0, 1)) * 255).astype(np.uint8)[..., None], 3, 2))
    out, conf, eyes = gaze(s, rig, s.P, ims=ims, mm=IRIS, apart=APART)

ok = eyes.any(1)
check("shots read", ok.mean(), .9, least=True)
off = np.degrees(np.abs(out - true))[ok]
check("direction off sideways, degrees (looking ahead: %.0f)" % np.degrees(np.median(np.abs(true[:, 0]))), np.median(off[:, 0]), 1.5)
check("direction off up and down, degrees (looking ahead: %.0f)" % np.degrees(np.median(np.abs(true[:, 1]))), np.median(off[:, 1]), 2.5)
check("worst, degrees", off.max(), 7.)
done("gaze")
