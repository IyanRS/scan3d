"""A made-up subject for the face tests: the average head of the head model, posed by known cameras, jaws and expressions.
Not a test itself. Needs the FLAME file (models/flame/facefit_flame.npz) and a GPU, like the code it feeds."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scan3d.face.common import EPS, F0, KP_LO, KP_UP, MP, T32, T64, WORK, State, gl   # noqa: E402
from scan3d.facefit import Model, expm                                                 # noqa: E402

FAILED = []


def check(name, value, limit, least=False):
    good = value >= limit if least else value <= limit
    if not good:
        FAILED.append(name)
    print(f"{'ok  ' if good else 'FAIL'} {name}: {value:.3g} ({'at least' if least else 'limit'} {limit:g})")


def done(name):
    print(f"{name} {'FAIL: ' + ', '.join(FAILED) if FAILED else 'PASS'}")
    sys.exit(bool(FAILED))


def turned(yaw, pitch=0., roll=0.):
    """Head space to camera (x right, y down, z away), degrees."""
    a, b, c = np.radians([yaw, pitch, roll])
    Y = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    X = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return np.diag([1., -1, -1]) @ Z @ X @ Y


def heads(M, yaw, jaw=0., e=None, seed=0, scale=1600.):
    """Posed heads as saved in eyestate_*.npz. jaw in degrees, scale in crop pixels per metre."""
    rng = np.random.default_rng(seed)
    n = len(yaw)
    e = np.zeros((n, M.E.shape[2])) if e is None else e
    j = np.zeros((n, 3))
    j[:, 0] = np.radians(jaw)
    X, J = M.v.cpu().numpy(), M.J.cpu().numpy()
    P, _ = pose(M, X, J, e, j)
    R = np.array([turned(y, rng.uniform(-12, 12), rng.uniform(-10, 10)) for y in yaw])
    f = np.full(n, 256 / np.tan(np.radians(8.) / 2))
    t = np.zeros((n, 3))
    t[:, 2] = f / scale
    t[:, :2] = -np.einsum("nij,nj->ni", R, P[:, :3931].mean(1))[:, :2]
    return dict(P=P, R=R, t=t, f=f, pp=np.full((n, 2), 255.5), names=np.array([f"made_up_{i:06d}.png" for i in range(n)]), X=X,
        e=e, jaw=j, J=J, uv=np.zeros((n, 1, 2)), lips_ok=np.ones(n, bool))


def pose(M, X, J, e, j):
    Y = T64(X) + torch.einsum("vie,ne->nvi", M.E, T64(e))
    T = torch.einsum("nij,nvj->nvi", expm(T64(j)), Y - T64(J))
    w = M.wj[:, None]
    return (w * (T + T64(J)) + (1 - w) * Y).cpu().numpy(), Y


def save(root, tag, E, kp=None, noise=None, skin=None):
    """Writes the files State and Painter read."""
    H = Path(root).joinpath(*WORK)
    H.mkdir(parents=True, exist_ok=True)
    (Path(root) / "head" / "crops").mkdir(exist_ok=True)
    n = len(E["names"])
    np.savez(H / f"eyestate_{tag}.npz", **E)
    np.savez(H / "crop_kp.npz", names=E["names"], kp=np.zeros((n, 308, 3)) if kp is None else kp,
        noise=np.ones((n, 308)) if noise is None else noise)
    np.savez(H / "crop_skin.npz", names=E["names"], skin=np.ones((n, 512, 512), bool) if skin is None else skin)
    return H


def landmarks(s, q, sd, rng):
    """Lid landmarks read off projected heads q (N,V,2) with sd pixels of noise."""
    from scan3d.face.common import CURVE
    kp = np.zeros((s.N, 308, 3))
    for e in "LR":
        for ids, cur in zip((KP_UP[e], KP_LO[e]), CURVE[e]):
            c = q[:, list(cur)]
            at = np.linspace(.04, .96, len(ids)) * (len(cur) - 1)
            i = np.floor(at).astype(int).clip(0, len(cur) - 2)
            kp[:, ids, :2] = c[:, i] + (c[:, i + 1] - c[:, i]) * (at - i)[None, :, None] + rng.normal(0, sd, (s.N, len(ids), 2))
            kp[:, ids, 2] = 1
    return kp


def write_picture(root, name, x):
    """x (H,W,3) BGR 0..255"""
    cv2.imwrite(str(Path(root) / "head" / "crops" / name), x)
