"""Check of the volume -> mesh step (scan3d/mesh.py) on a made-up shape: a ball with a finger-thick
rod sticking out, seen in depth maps from all round, fused, and meshed.

Passes if the mesh lies on the true surface (median within a tenth of a voxel), is closed and faces
outwards (positive volume, within 2% of the true one), and keeps the rod at its true thickness.

    python tests/mesh_term.py
"""
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scan3d.mesh import Tsdf, keep_largest, look_at, sphere_dirs  # noqa: E402

BALL_R, ROD_R, ROD_END = 0.10, 0.008, 0.20      # m
VOXEL, VIEWS, PX = 0.004, 48, 288        # pixels about 0.4 voxel, as in the real run


def sdf(p):
    ball = p.norm(dim=-1) - BALL_R
    x = p[..., 0].clamp(0.0, ROD_END)
    rod = torch.stack([p[..., 0] - x, p[..., 1], p[..., 2]], -1).norm(dim=-1) - ROD_R
    return torch.minimum(ball, rod)


def depth_map(cam, R, K, px):
    """z-depth of the shape by sphere tracing, and which pixels hit it."""
    v, u = torch.meshgrid(torch.arange(px, dtype=torch.float32), torch.arange(px, dtype=torch.float32), indexing="ij")
    d = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
    dirs = torch.nn.functional.normalize(d, dim=-1) @ R           # camera -> world
    t = torch.zeros(px, px)
    for _ in range(200):
        t = t + sdf(cam + dirs * t[..., None]).clamp(min=0)     # exact distances: never overshoots
    hit = sdf(cam + dirs * t[..., None]).abs() < 1e-4
    z = (dirs * t[..., None]) @ R.T
    return z[..., 2], hit


def main():
    torch.manual_seed(0)
    lo, hi = torch.tensor([-0.13, -0.13, -0.13]), torch.tensor([0.23, 0.13, 0.13])
    centre = (lo + hi) / 2
    radius = float((hi - lo).norm() / 2)
    dist = radius * 2.5
    f = PX / 2 / math.tan(math.asin(radius / dist) * 1.03)
    K = torch.tensor([[f, 0, PX / 2], [0, f, PX / 2], [0, 0, 1]])
    vol = Tsdf(lo, hi, VOXEL, dev="cpu")
    t0 = time.time()
    for dvec in sphere_dirs(VIEWS):
        cam = centre + dvec * dist
        R = look_at(cam, centre)
        z, hit = depth_map(cam, R, K, PX)
        vol.fuse(z, hit, K, R, cam)
    v, fc = vol.surface()
    v, fc = keep_largest(v, fc)
    err = sdf(v).abs() / VOXEL
    import trimesh
    m = trimesh.Trimesh(v.numpy(), fc.numpy(), process=True)
    true_vol = 4 / 3 * math.pi * BALL_R ** 3 + math.pi * ROD_R ** 2 * (ROD_END - BALL_R) + 2 / 3 * math.pi * ROD_R ** 3
    rod = v[(v[:, 0] > 0.13) & (v[:, 0] < 0.18)]
    rod_r = rod[:, 1:].norm(dim=-1).median() if len(rod) else torch.tensor(float("nan"))
    print(f"{len(v)} vertices, {len(fc)} triangles in {time.time() - t0:.1f}s")
    print(f"distance to the true surface: median {err.median():.3f}, 95th percentile {err.quantile(0.95):.3f} voxels")
    print(f"closed: {m.is_watertight}; volume {m.volume * 1e6:.1f} cm3 vs true {true_vol * 1e6:.1f} cm3")
    print(f"rod radius {rod_r * 1000:.1f} mm (true {ROD_R * 1000:.0f} mm, {len(rod)} vertices)")
    ok = (err.median() < 0.1 and m.is_watertight and m.volume > 0 and abs(m.volume / true_vol - 1) < 0.02
          and abs(float(rod_r) - ROD_R) < 0.25 * VOXEL)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
