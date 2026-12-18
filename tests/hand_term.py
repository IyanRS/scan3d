"""Check that registration's hand term recovers finger poses from 2D hand keypoints.

Poses SMPL-X hands with known finger curls and wrist turns, projects the 42 hand
points as a close-up keypoint detector would see them (noise, some points missing,
some wrong), starts from a guess with the fingers and the whole arm off, and runs the
same hand term and prior registration uses. Needs the SMPL-X files (see README); runs on the CPU in under a minute.

    python tests/hand_term.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scan3d.body_model import SMPLXLite  # noqa: E402
from scan3d.hands import HAND_NAMES, SIDES, smplx_hand_points  # noqa: E402
from scan3d.paths import smplx_path  # noqa: E402
from scan3d.register import ARM_POSE, HAND_SIGMA, ROT_SIGMA, WRIST_POSE, hand_prior, hand_term  # noqa: E402

B, DIST, ITERS = 16, 3.0, 300
NOISE, DROP = 0.05, 0.1          # keypoint noise (fraction of hand length), share of points missing
START_FINGER, START_ARM = 0.3, 0.25     # rad: how far the starting guess is from the truth


def finger_pose(rng, n):
    """(n,30,3) mostly-flexion finger poses, both hands (flat-hand convention: zeros = open)."""
    p = rng.normal(0, 0.15, (n, 2, 15, 3))
    curl = rng.uniform(0, 1.2, (n, 2, 15))
    p[:, 0, :, 2] -= curl[:, 0]        # left hand: fingers along +x, palm down: curl about -z
    p[:, 1, :, 2] += curl[:, 1]        # right hand: fingers along -x
    thumb = slice(12, 15)
    p[:, :, thumb] = rng.normal(0, 0.3, (n, 2, 3, 3))
    return torch.tensor(p.reshape(n, 30, 3), dtype=torch.float32)


def run(model, hand_px, outliers=0.0, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    hp = [x for s in SIDES for x in smplx_hand_points(model)[s]]
    h_isj = torch.tensor([k == "joint" for k, _ in hp])
    h_id = torch.tensor([i for _, i in hp])
    f = hand_px * DIST / 0.095                 # hand (wrist to middle knuckle) about hand_px wide

    def to_map(X):
        z = X[..., 2].clamp(min=0.05)
        return torch.stack([X[..., 0] / z * f + 256, X[..., 1] / z * f + 256], -1), z

    go = torch.tensor([[np.pi, 0, 0]], dtype=torch.float32).expand(B, 3)    # facing the camera
    tr = torch.tensor([[0, 0, DIST]], dtype=torch.float32).expand(B, 3)
    betas = torch.zeros(1, model.num_betas if hasattr(model, "num_betas") else 10)
    pose_t = torch.zeros(B, 21, 3)
    pose_t[:, WRIST_POSE] = torch.tensor(rng.normal(0, 0.6, (B, 2, 3)), dtype=torch.float32)
    ex_t = torch.zeros(B, 33, 3)
    ex_t[:, 3:] = finger_pose(rng, B)

    def points(pose, ex):
        o = model(betas, go, pose, tr, ex)
        P = torch.where(h_isj[None, :, None], o.joints[:, h_id.clamp(max=o.joints.shape[1] - 1)], o.vertices[:, h_id])
        return P, to_map(P)[0]

    with torch.no_grad():
        P_t, xy_t = points(pose_t, ex_t)
    xy = xy_t.reshape(B, 2, 21, 2)
    L = (xy[:, :, 0] - xy[:, :, HAND_NAMES.index("middle_base")]).norm(dim=-1)   # (B,2) px
    hkp = xy_t + torch.randn_like(xy_t) * NOISE * L.repeat_interleave(21, 1)[..., None]
    # wrong detections: a point moved to a random place on the same hand (e.g. the wrong finger)
    wrong = torch.tensor(rng.uniform(0, 1, (B, 42)) < outliers)
    other = xy_t.reshape(B, 2, 21, 2)[:, :, torch.randint(21, (21,))].reshape(B, 42, 2)
    hkp = torch.where(wrong[..., None], other, hkp)
    hconf = torch.tensor(rng.uniform(0, 1, (B, 42)) > DROP, dtype=torch.float32)
    hsig = (HAND_SIGMA * L).clamp(min=0.5)[..., None].expand(B, 2, 21).reshape(B, 42)

    pose0 = pose_t.clone()
    # the whole arm starts off (collar, shoulder, elbow, wrist), as when the arm is out of view
    pose0[:, ARM_POSE] += torch.tensor(rng.normal(0, START_ARM, (B, len(ARM_POSE), 3)), dtype=torch.float32)
    ex0 = ex_t.clone()
    ex0[:, 3:] += torch.tensor(rng.normal(0, START_FINGER, (B, 30, 3)), dtype=torch.float32)

    d_hand = torch.zeros(B, 30, 3, requires_grad=True)
    d_arm = torch.zeros(B, len(ARM_POSE), 3, requires_grad=True)
    opt = torch.optim.Adam([d_hand, d_arm], lr=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS, eta_min=0.002)

    def current():
        pose = pose0.clone()
        pose[:, ARM_POSE] = pose0[:, ARM_POSE] + d_arm
        ex = ex0.clone()
        ex[:, 3:] = ex0[:, 3:] + d_hand
        return pose, ex

    def report():
        with torch.no_grad():
            P, xyp = points(*current())
        e2 = ((xyp - xy_t).norm(dim=-1).reshape(B, 2, 21) / L[..., None]).flatten()
        e3 = (P - P_t).norm(dim=-1).flatten() * 1000
        return float(e2.median()), float((e2 < 0.1).float().mean()), float(e3.median())

    before = report()
    for _ in range(ITERS):
        pose, ex = current()
        o = model(betas, go, pose, tr, ex)
        e = hand_term(h_isj, h_id, o.joints, o.vertices, to_map, hkp, hsig, hconf)
        # same weights as registration: priors enter at 0.02, each arm joint as 1 of the 21 body joints
        pr = hand_prior(d_hand) + (d_arm ** 2).sum(-1).sum(-1).mean() / 21 / ROT_SIGMA ** 2
        loss = e + 0.02 * pr
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    after = report()
    return float(L.mean()), before, after


def main():
    model = SMPLXLite(smplx_path("male"))
    ok = True
    # the term is measured in units of each hand's size, so small and large hands behave alike
    for hand_px, outl in ((12, 0.0), (40, 0.0), (40, 0.1)):
        L, (b2, b10, b3), (a2, a10, a3) = run(model, hand_px, outl)
        print(f"hand about {L:.0f} px, {outl:.0%} wrong points: 2D error {b2:.1%} -> {a2:.1%} of hand length "
              f"(within 10%: {b10:.0%} -> {a10:.0%}), 3D error {b3:.1f} -> {a3:.1f} mm")
        # 2D must reach the keypoint noise level; 3D must improve (depth stays partly ambiguous)
        ok &= a2 < (1.5 if outl == 0 else 2.0) * NOISE and a3 < 0.8 * b3
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
