"""Checks the light that the head can block (scan3d/face/shade.py): where a lamp's shadow falls, and lamps found again from noisy
shading on one part of the skin, judged on the other part.

    python tests/shade_term.py
"""
import numpy as np
import torch

from face_made_up import MP, T32, Model, check, done
from scan3d.face.shade import Blockers, smoother, solve, sphere
from scan3d.facefit import normals

rng = np.random.default_rng(6)
torch.manual_seed(6)
M = Model(MP)
X, n = M.v.float(), normals(M.v[None], M.faces)[0].float()
eye = (M.faces >= 3931).all(1)
F = M.faces[M.use[M.faces].all(1) | eye].int().contiguous()
skin = (torch.arange(len(X), device="cuda") < 3931) & M.use

# 1. a lamp straight above: the upper lip under the nose is dark, the bridge of the nose is not
up = Blockers(X, F, T32([[0, .9, .436]]))
v = X.cpu().numpy()
tip = v[np.argmax(v[:3931, 2])]
lip = v[M.lips[0].cpu().numpy()].mean(0)
under = (np.abs(v[:, 0] - tip[0]) < .006) & (v[:, 1] < tip[1] - .008) & (v[:, 1] > lip[1] + .004) & (v[:, 2] > lip[2] - .02) & skin.cpu().numpy()
above = (np.abs(v[:, 0] - tip[0]) < .004) & (v[:, 1] > tip[1] + .008) & (v[:, 1] < tip[1] + .025) & (v[:, 2] > lip[2]) & skin.cpu().numpy()
t = up.reach(X, n)[:, 0].cpu().numpy()
check(f"light under the nose, share of what is on it ({under.sum()} and {above.sum()} points)", np.median(t[under]) / np.median(t[above]), .3)

# 2. three lamps and dim light from everywhere, found from two thirds of the patches of the front of the head
D = sphere()
b = Blockers(X, F, D)
k = skin & (n[:, 2] > .1)
T = b.reach(X[k], n[k])
k[torch.nonzero(k)[:, 0][T.mean(1) < .03]] = False                       # deep in the nostrils nothing arrives
T = b.reach(X[k], n[k])
patch = ((X[k] * 1e3 / 14).floor().long() * torch.tensor([97, 31, 1], device="cuda")).sum(1) % 5000
left = torch.tensor(rng.random(5000) < .35, device="cuda")[patch]
off, flat = [], []
for _ in range(8):
    x = torch.full((len(D), 3), .01, device="cuda")
    x[torch.tensor(rng.choice(np.flatnonzero(D[:, 2].cpu().numpy() > 0), 3, replace=False), device="cuda")] += T32(rng.uniform(.3, .9, (3, 3)))
    y = (T @ x).log()
    got = solve(T[None], (y + .05 * torch.randn_like(y))[None], (~left).float()[None], smoother(D), rounds=12)[0]
    e = ((T @ got).clamp_min(1e-3).log() - y)[left]
    off.append(float(e.pow(2).mean().sqrt()))
    flat.append(float(y[left].std()))
    if got.min() < 0:
        check("no lamp takes light away", -float(got.min()), 0)
check(f"light on the patches left out off by, log (even light: {np.median(flat):.2f})", np.median(off), .1)
done("shade")
