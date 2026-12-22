"""Check of the fast disc carrying (scan3d/avatar.py, December 2026) against the plain maths it replaced, on
made-up data small enough for the CPU: random body transforms (rotation times a mild stretch, as linear blend
skinning gives), random discs, 4 neighbours each.

Passes if, against the old formulas (gather + batched products, SVD, quaternion -> matrix -> quaternion):
- the nearest rotation (Newton's polar iteration) matches the SVD's to 1e-5,
- disc centres and turns match to 1e-5, for both the gather and the sparse blend,
- gradients for the disc centres, turns and the body transforms match to 1e-4 (relative),
and the per-frame optimizer (RowAdam) only moves the row of the frame shown.

    python tests/carry_term.py
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scan3d.avatar import Carrier, RowAdam, blend_matrices, mat_to_quat, orthonormal, quat_to_mat  # noqa: E402

torch.manual_seed(0)
V, N = 200, 3000


def random_rot(n):
    q = torch.nn.functional.normalize(torch.randn(n, 4), dim=-1)
    return quat_to_mat(q)


def svd_rot(M):
    U, _, Vh = torch.linalg.svd(M)
    d = torch.det(U @ Vh)
    U = torch.cat([U[..., :2], U[..., 2:] * d[..., None, None]], -1)
    return U @ Vh


def old_carry(b, means, quats, idx, wts):
    T = torch.einsum("nk,nkij->nij", wts, b["Tv"][idx])
    xr = means + torch.einsum("nk,nkc->nc", wts, b["delta"][idx])
    x = torch.einsum("nij,nj->ni", T[:, :3, :3], xr) + T[:, :3, 3]
    return x, mat_to_quat(b["R"][idx[:, 0]] @ quat_to_mat(quats))


def same_rotation(q0, q1):
    return float((quat_to_mat(q0) - quat_to_mat(q1)).abs().max())


ok = True


def check(name, err, tol):
    global ok
    good = err <= tol
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {name}: {err:.2e} (allowed {tol:.0e})")


# body: per-vertex transforms = rotation x stretch (0.9..1.1) + translation, as LBS blends give
A = random_rot(V) @ torch.diag_embed(0.9 + 0.2 * torch.rand(V, 3)) @ random_rot(V)
Tv0 = torch.eye(4).repeat(V, 1, 1)
Tv0[:, :3, :3] = A
Tv0[:, :3, 3] = torch.randn(V, 3) * 0.3
delta = torch.randn(V, 3) * 0.01
check("nearest rotation vs SVD", float((orthonormal(A) - svd_rot(A)).abs().max()), 1e-5)
# skinning blends of nearly opposite turns (half each, 179 degrees apart) are nearly singular
qa = torch.nn.functional.normalize(torch.randn(2000, 4), dim=-1)
ax = torch.nn.functional.normalize(torch.randn(2000, 3), dim=-1)
qb = torch.cat([torch.full((2000, 1), math.cos(3.13 / 2)), ax * math.sin(3.13 / 2)], 1)
Ra = quat_to_mat(qa)
B = 0.5 * Ra + 0.5 * Ra @ quat_to_mat(qb)
check("nearest rotation vs SVD, nearly singular blends", float((orthonormal(B) - svd_rot(B)).abs().max()), 1e-3)

idx = torch.stack([torch.randperm(V)[:4] for _ in range(N)])
wts = torch.rand(N, 4) + 0.1
wts = wts / wts.sum(-1, keepdim=True)
means0 = torch.randn(N, 3) * 0.2
quats0 = torch.randn(N, 4)
blend = blend_matrices(idx, wts, V)

results = {}
for name in ("old", "gather", "sparse"):
    Tv = Tv0.clone().requires_grad_(True)
    means = means0.clone().requires_grad_(True)
    quats = quats0.clone().requires_grad_(True)
    R = svd_rot(Tv0[:, :3, :3]) if name == "old" else orthonormal(Tv0[:, :3, :3])
    b = dict(Tv=Tv, R=R, delta=delta)
    if name == "old":
        x, q = old_carry(b, means, quats, idx, wts)
    else:
        x, q = Carrier.carry(b, means, quats, idx, wts, blend if name == "sparse" else None)
    w = torch.linspace(0.5, 1.5, 3)
    rot = quat_to_mat(q)                       # the loss sees rotations, not the quaternion's sign
    loss = (x * w).sum() + (rot * torch.arange(9.0).view(3, 3)).sum()
    loss.backward()
    results[name] = (x.detach(), q.detach(), Tv.grad, means.grad, quats.grad)

x0, q0, gT0, gm0, gq0 = results["old"]
for name in ("gather", "sparse"):
    x1, q1, gT1, gm1, gq1 = results[name]
    check(f"{name}: disc centres", float((x1 - x0).abs().max()), 1e-5)
    check(f"{name}: disc turns", same_rotation(q0, q1), 1e-5)
    for what, g0, g1 in (("body transforms", gT0, gT1), ("disc centres", gm0, gm1), ("disc turns", gq0, gq1)):
        check(f"{name}: gradient, {what}", float((g1 - g0).abs().max() / g0.abs().max()), 1e-4)

# RowAdam: only the shown row moves
p = torch.nn.Parameter(torch.zeros(5, 3))
o = RowAdam([p], 0.1)
(p[2] ** 2 - p[2]).sum().backward()
before = p.detach().clone()
o.step(2)
moved = ((p.detach() - before).abs().sum(1) > 0).nonzero().flatten().tolist()
check("per-frame optimizer moves only row 2", float(moved != [2]), 0)

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
