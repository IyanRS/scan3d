"""Checks that a head whose shape is known is posed right in shots it was not solved from, whatever lens took them: near and wide or far
and narrow, from the network's landings with noise on them.

    python tests/pose_term.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scan3d.face.common import MP              # noqa: E402
from scan3d.facefit import Fit, Model, expm    # noqa: E402

FAILED = []


def check(name, good):
    if not good:
        FAILED.append(name)
    print(f"{'ok  ' if good else 'FAIL'} {name}")


rng = np.random.default_rng(0)
M = Model(MP)
X = M.v.cpu().numpy()
N = 12
R0 = np.diag([1., -1, -1])                       # looking at the camera, y down
for lens in (1000., 2300., 5000.):               # focal length in pixels of the 512 px crop: about 29, 13 and 6 degrees across
    a = np.radians(np.c_[rng.uniform(-25, 25, N), rng.uniform(-45, 45, N), rng.uniform(-10, 10, N)])
    R = np.einsum("ij,njk->nik", R0, expm(torch.tensor(a)).cpu().numpy())
    t = np.c_[rng.uniform(-.01, .01, (N, 2)), np.full(N, lens * .22 / 360)]
    C = np.einsum("nij,vj->nvi", R, X) + t[:, None]
    uv = lens * C[..., :2] / C[..., 2:] + 256
    F = Fit(M, uv + rng.normal(0, .7, uv.shape), np.full(uv.shape[:2], 1.5), np.full((N, 2), 256.), 256 / np.tan(np.radians(4)),
        W_focal=1.0, D=np.zeros_like(X), W_shape=1e13).run(40)
    Q = F.R.cpu().numpy()
    turn = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", Q, R) - 1) / 2, -1, 1)))
    P, _, _, _, q = F.project(slice(0, N), F.m.neutral(F.b, F.D))
    off = np.median(np.linalg.norm(q.cpu().numpy() - uv, axis=2)[:, M.use.cpu().numpy()], 1)
    f = F.lf.exp().cpu().numpy().ravel()
    check(f"lens {lens:.0f}: head turned right, worst {turn.max():.2f} deg", turn.max() < 1.5)
    check(f"lens {lens:.0f}: skin lands right, worst {off.max():.2f} px", off.max() < .5)
    print(f"     lens found: {np.median(f):.0f}")
print(f"pose {'FAIL: ' + ', '.join(FAILED) if FAILED else 'PASS'}")
sys.exit(bool(FAILED))
