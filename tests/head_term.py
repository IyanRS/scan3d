"""CPU check of the head stage's building blocks (scan3d/head.py), on made-up data with known answers:
the heatmap peak finder, the rotation/size/shift fit, the smooth warp, the triangle drawing with its
barycentric coordinates, the quick depth picture, and the camera written as image scale plus perspective.

    python tests/head_term.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scan3d.head import (decode_heatmaps, depth_picture, raster, similarity, smooth_warp,   # noqa: E402
                         surface_points, surface_samples)

rng = np.random.default_rng(0)
ok = True


def check(name, value, limit):
    global ok
    good = value <= limit
    ok &= bool(good)
    print(f"{'ok  ' if good else 'FAIL'} {name}: {value:.3g} (limit {limit:g})")


# 1. heatmap peaks between pixels
yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(48.0), indexing="ij")
true = torch.tensor([[10.3, 20.7], [30.5, 40.25], [22.0, 33.6]])
hm = torch.stack([torch.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2)) for x, y in true])
got = decode_heatmaps(hm)
# (the plain peak is off by up to half a heatmap pixel)
check("heatmap peak, px", float((got[:, :2] - true).abs().max()), 0.1)

# 2. rotation, size and shift between two point sets
A = rng.normal(size=(60, 3)) * 0.05
ang = 0.7
Q = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1.0]])
B = 1.3 * A @ Q.T + np.array([0.1, -0.2, 0.3])
Qf, sf, cf = similarity(A, B, np.ones(len(A)))
check("similarity: points meet, m", float(np.abs(sf * A @ Qf.T + cf - B).max()), 1e-9)
check("similarity: size", abs(sf - 1.3), 1e-9)

# 3. the smooth warp: exact for a plain shift and stretch, close for a gentle bend
src = rng.uniform(-0.08, 0.08, size=(30, 3))
lin = src * np.array([1.05, 0.97, 1.0]) + np.array([0.002, 0.0, -0.001])
check("warp of a stretch, m", float(np.abs(smooth_warp(src, lin, 0.002)(src) - lin).max()), 2e-4)
bend = src + 0.004 * np.sin(src[:, [1, 2, 0]] * 20)
probe = rng.uniform(-0.06, 0.06, size=(200, 3))
want = probe + 0.004 * np.sin(probe[:, [1, 2, 0]] * 20)
check("warp of a bend, away from the given points, m", float(np.median(np.linalg.norm(smooth_warp(src, bend, 0.0005)(probe) - want, axis=1))), 1.5e-3)

# 4. drawing triangles: every drawn pixel's barycentric coordinates give back that pixel
n = 96                      # triangles a few millimetres across, as on the head
u, v = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, n, endpoint=False), indexing="ij")
P = np.stack([np.sin(u) * np.cos(v), np.cos(u), np.sin(u) * np.sin(v)], -1).reshape(-1, 3) * 0.1
idx = np.arange(n * n).reshape(n, n)
quads = np.stack([idx[:-1], np.roll(idx, -1, 1)[:-1], np.roll(idx, -1, 1)[1:], idx[1:]], -1).reshape(-1, 4)
faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
cam = P + np.array([0, 0, 1.0])
f, size = 900.0, 240
xy = np.stack([f * cam[:, 0] / cam[:, 2] + size / 2, f * cam[:, 1] / cam[:, 2] + size / 2], 1)
fid, bary, zb = raster(xy, cam[:, 2], faces, (size, size))
hit = fid >= 0
back = (xy[faces[fid[hit]]] * bary[hit][..., None]).sum(1)
ys, xs = np.where(hit)
check("drawing: pixel from its barycentric coordinates, px", float(np.abs(back - np.stack([xs, ys], 1)).max()), 1e-3)
pts, _ = surface_points(cam, faces, fid, bary)
check("drawing: the nearest surface wins, m", float(np.abs(pts[hit][:, 2] - zb[hit]).max()), 1e-5)
check("drawing: a ball of radius 0.1 m covers the right area, %", abs(hit.sum() / (np.pi * (f * 0.1 / np.sqrt(1 - 0.01)) ** 2) - 1) * 100, 3)

# 5. the quick depth picture agrees with the exact one away from the outline
quick = depth_picture(xy, cam[:, 2], faces, (size, size))
inner = hit & (np.hypot(xs.mean() - np.arange(size)[None], ys.mean() - np.arange(size)[:, None]) < 0.8 * f * 0.1)
check("depth picture against exact depth, m", float(np.abs(quick - zb)[inner].max()), 0.008)

# 6. points spread over triangles lie on them
sp, fi, ba = surface_samples(P, faces)
check("surface samples: barycentric coordinates sum to one", float(np.abs(ba.sum(1) - 1).max()), 1e-12)
check("surface samples: on the ball, m", float(np.abs(np.linalg.norm(sp, axis=1) - 0.1).max()), 2e-3)

# 7. the camera as image scale + perspective: with no perspective it is a plain scaling, and it matches an
#    ordinary camera at the same distance
X = rng.normal(size=(50, 3)) * 0.05
d, fpx = 4.0, 8000.0
ordinary = fpx * X[:, :2] / (X[:, 2:3] + d)
ours = (fpx / d) * X[:, :2] / (1 + X[:, 2:3] / d)
check("camera: scale + perspective against focal + distance, px", float(np.abs(ordinary - ours).max()), 1e-9)

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
