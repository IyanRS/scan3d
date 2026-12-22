"""CPU check of the texture bake (scan3d/bake.py) on a case with known answers: a flat 10 cm square mesh, and
discs (1 mm apart, 1.2 mm across) lying on a 2 mm high bump above it, painted with a known pattern, with one
strip left without discs. The bake must find the pattern's colours, the bump's height as displacement, the
surface's tilt as normal, and no coverage over the empty strip; also the UV convention (texture row 0 at the top).

    python tests/bake_term.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scan3d.avatar import mat_to_quat                 # noqa: E402
from scan3d.bake import bake, save_maps               # noqa: E402

torch.manual_seed(0)
L, n = 0.1, 21                                         # square side (m), vertices per side
g = np.linspace(0, L, n)
X, Y = np.meshgrid(g, g)
verts = torch.tensor(np.stack([X.ravel(), Y.ravel(), np.zeros(n * n)], 1), dtype=torch.float32)
faces = []
for r in range(n - 1):
    for c in range(n - 1):
        a, b, d, e = r * n + c, r * n + c + 1, (r + 1) * n + c, (r + 1) * n + c + 1
        faces += [[a, b, e], [a, e, d]]                # counter-clockwise seen from +z: normal +z
faces = np.array(faces)
face_uv = (verts[faces][..., :2] / L).numpy()          # u = x / L, v = y / L


def bump(x, y):
    return 0.002 * np.exp(-((x - 0.05) ** 2 + (y - 0.05) ** 2) / (2 * 0.015 ** 2))


def pattern(x, y):
    return np.stack([0.5 + 0.4 * np.sin(2 * np.pi * x / 0.04), 0.5 + 0.4 * np.cos(2 * np.pi * y / 0.04),
                     np.full_like(x, 0.3)], -1)


def gap(x):
    return (x > 0.07) & (x < 0.08)                     # a strip with no discs


s = np.arange(-0.004, L + 0.004, 0.001)
DX, DY = [a.ravel() + np.random.default_rng(0).uniform(-2e-4, 2e-4, a.size) for a in np.meshgrid(s, s)]
keep = ~gap(DX)
DX, DY = DX[keep], DY[keep]
Z = bump(DX, DY)
h = 1e-5
nrm = np.stack([-(bump(DX + h, DY) - bump(DX - h, DY)) / (2 * h), -(bump(DX, DY + h) - bump(DX, DY - h)) / (2 * h),
                np.ones_like(DX)], 1)
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
t1 = np.cross(nrm, [0, 1, 0]); t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
t2 = np.cross(nrm, t1)
R = torch.tensor(np.stack([t1, t2, nrm], 2), dtype=torch.float32)   # columns: axes, normal
discs = dict(centre=torch.tensor(np.stack([DX, DY, Z], 1), dtype=torch.float32), axes=R,
             scale=torch.full((len(DX), 2), 0.0012 / 2), opacity=torch.full((len(DX),), 0.95),
             colour=torch.tensor(pattern(DX, DY), dtype=torch.float32))
assert torch.allclose(R, __import__("scan3d.avatar", fromlist=["quat_to_mat"]).quat_to_mat(mat_to_quat(R)), atol=1e-5)

T = 128
maps = bake(verts, faces, face_uv, discs, T=T, chunk=4096)
rows, cols = np.nonzero(maps["mask"])
tx, ty = (cols + 0.5) / T * L, (1 - (rows + 0.5) / T) * L    # row 0 is the top of the texture: v = 1
inner = (tx > 0.005) & (tx < L - 0.005) & (ty > 0.005) & (ty < L - 0.005)
cov = maps["coverage"][rows, cols]
ok = True


def check(name, value, limit, above=False):
    global ok
    good = value >= limit if above else value <= limit
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {name}: {value:.3g} ({'at least' if above else 'limit'} {limit:g})")


sel = inner & ~gap(tx) & (np.abs(tx - 0.07) > 0.003) & (np.abs(tx - 0.08) > 0.003)
check("share of the map covered", float(maps["mask"].mean()), 0.95, above=True)
# discs 1 mm apart, 0.6 mm standard deviation, opacity 0.95, jittered: about 0.94 between four of them, a little
# less where the jitter opens a gap
check("coverage where there are discs, median", float(np.median(cov[sel])), 0.95, above=True)
check("coverage where there are discs, lowest", float(cov[sel].min()), 0.8, above=True)
check("coverage over the empty strip, highest", float(cov[inner & gap(tx) & (np.abs(tx - 0.075) < 0.002)].max()), 0.05)
col = maps["colour"][rows, cols] / np.maximum(cov, 1e-6)[:, None]
check("colour error, mean", float(np.abs(col[sel] - pattern(tx[sel], ty[sel])).mean()), 0.02)
check("colour error, 99th percentile", float(np.percentile(np.abs(col[sel] - pattern(tx[sel], ty[sel])), 99)), 0.06)
d = maps["disp"][rows, cols]
e = np.abs(d[sel] - bump(tx[sel], ty[sel])) * 1000
check("displacement error, median (mm)", float(np.median(e)), 0.05)
check("displacement error, worst (mm)", float(e.max()), 0.3)
check("bump top found (mm)", float(np.nanmax(d) * 1000), 1.9, above=True)
nb = maps["normal"][rows, cols][sel]
want = np.stack([-(bump(tx[sel] + h, ty[sel]) - bump(tx[sel] - h, ty[sel])) / (2 * h),
                 -(bump(tx[sel], ty[sel] + h) - bump(tx[sel], ty[sel] - h)) / (2 * h), np.ones(sel.sum())], 1)
want /= np.linalg.norm(want, axis=1, keepdims=True)
check("normal error, worst (degrees)", float(np.degrees(np.arccos(np.clip((nb * want).sum(1), -1, 1))).max()), 2.0)
with tempfile.TemporaryDirectory() as tmp:
    info = save_maps(Path(tmp), maps, "test")
    check("maps written, covered share", info["covered_share"], 0.85, above=True)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
