"""Synthetic check of the colour-without-light pieces (scan3d/light.py), on the CPU.

A body-like set of surface points (skin, a white top, dark blue trousers) is filmed in
frames that each have their own coloured lights: a coloured fill plus one or two coloured
directional lights, all under one overall tint (neutral, warm lamp light, a purple stage
wash, a green cast). The camera sees the half facing it, picks its exposure, clips and
rounds to 8 bits. Normals reach the model with ~10 degrees of error, as from Sapiens.

1. Colour per point + light per frame on the normals vs. the same with one colour gain per
   frame (what the avatar has now): how close each point's colour comes, up to the tint.
2. The overall tint from skin colour alone and with the white top: how close the skin and
   the top come to their daylight colour, for light, medium and dark skin.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scan3d.light import (SKIN_BAND, SH_C, channel_weight, log_chroma, overall_tint, sh_basis,  # noqa: E402
                          sh_neutral, sh_prior, tint_gains, to_srgb)

N, FRAMES, ITERS = 1500, 40, 2500
NORMAL_NOISE = math.radians(10)
LUMA = torch.tensor([0.2126, 0.7152, 0.0722])


def band_point(along, across=0.0):
    b = SKIN_BAND
    return (torch.tensor(b["mean"]) + along * torch.tensor(b["main"]) + across * torch.tensor(b["cross"]))


def from_chroma(lc, y):
    rgb = torch.stack([torch.exp(lc[..., 0]), torch.ones_like(lc[..., 0]), torch.exp(lc[..., 1])], -1)
    return rgb * (y / (rgb @ LUMA))[..., None]


def scene(skin_along, skin_y, tint, white_top=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = torch.nn.functional.normalize(torch.randn(N, 3, generator=g), dim=-1)
    part = torch.zeros(N, dtype=torch.long)                 # 0 skin, 1 top, 2 trousers
    part[n[:, 1] > 0.35] = 2                                # (y down: lower body)
    part[(n[:, 1] > -0.25) & (n[:, 1] <= 0.35)] = 1
    lc = band_point(skin_along) + 0.03 * torch.randn(N, 2, generator=g)
    alb = from_chroma(lc, skin_y * (1 + 0.1 * torch.randn(N, generator=g)))
    top = torch.tensor([0.74, 0.76, 0.80]) if white_top else torch.tensor([0.55, 0.20, 0.08])   # white / rust
    alb[part == 1] = top * (1 + 0.03 * torch.randn((part == 1).sum(), 1, generator=g))
    alb[part == 2] = torch.tensor([0.04, 0.06, 0.14]) * (1 + 0.05 * torch.randn((part == 2).sum(), 1, generator=g))
    gain = tint_gains(tint)
    obs, vis, frames = [], [], []
    for f in range(FRAMES):
        view = torch.nn.functional.normalize(torch.randn(3, generator=g), dim=0)
        v = (n @ view) < -0.1                                # faces the camera
        fill = gain * (0.25 + 0.15 * torch.rand(3, generator=g)) * (1 + 0.5 * (torch.rand(3, generator=g) - 0.5))
        L = fill.expand(N, 3).clone()
        for _ in range(1 + int(torch.rand(1, generator=g) < 0.5)):
            d = torch.nn.functional.normalize(torch.randn(3, generator=g), dim=0)
            c = gain * (0.5 + torch.rand(3, generator=g))    # coloured key light
            L = L + c * (n @ d).clamp(min=0)[:, None]
        lin = alb * L
        expo = 0.85 / torch.quantile((lin[v] @ LUMA), 0.98)  # the camera exposes for the person
        enc = to_srgb(lin * expo)
        enc = (enc + 0.01 * torch.randn(enc.shape, generator=g)).clamp(0, 1)
        enc = torch.round(enc * 255) / 255
        obs.append(enc); vis.append(v)
    # what the model is given: noisy normals
    ax = torch.nn.functional.normalize(torch.randn(N, 3, generator=g), dim=-1)
    ang = NORMAL_NOISE * torch.randn(N, 1, generator=g).abs()
    n_seen = torch.nn.functional.normalize(n * torch.cos(ang) + torch.cross(ax, n, dim=-1) * torch.sin(ang), dim=-1)
    return dict(n=n_seen, alb=alb, part=part, obs=torch.stack(obs), vis=torch.stack(vis))


def fit(S, use_normals):
    obs, vis, n = S["obs"], S["vis"], S["n"]
    w = channel_weight(obs) * vis[..., None]
    a = torch.full((N, 3), 0.0, requires_grad=True)          # logit of linear colour
    sh = sh_neutral(FRAMES).requires_grad_(True)
    opt = torch.optim.Adam([{"params": [a], "lr": 0.05}, {"params": [sh], "lr": 0.05}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS)
    mask = torch.zeros(9); mask[0] = 1
    B = sh_basis(n)
    for _ in range(ITERS):
        s = sh if use_normals else sh * mask
        L = torch.einsum("nk,fck->fnc", B, s).clamp(min=0)                    # shading() for every frame
        pred = to_srgb(torch.sigmoid(a)[None] * L)
        loss = (w * (pred - obs).abs()).sum() / w.sum() + (1e-3 * sh_prior(sh) if use_normals else 0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    # gauge: colours as seen under the average light (constant term averaged over frames)
    with torch.no_grad():
        avg = (sh[:, :, 0] * SH_C[0]).mean(0)
        return torch.sigmoid(a) * avg


def chroma_err(est, true):
    """Distance in log colour ratios after removing the one tint that best aligns them (per point, median)."""
    d = log_chroma(est) - log_chroma(true)
    return float((d - d.median(0).values).norm(dim=-1).median())


def daylight(est, S, use_white):
    skin = S["part"] == 0
    skin_rgb = est[skin].mean(0)
    cands, ys = [], []
    if use_white:
        for p in (1, 2):
            c = est[S["part"] == p].mean(0)
            cands.append(c); ys.append(float(c @ LUMA / (skin_rgb @ LUMA)))
        order = np.argsort(ys)[::-1]
        cands = torch.stack([cands[i] for i in order]); ys = [ys[i] for i in order]
    r = overall_tint(skin_rgb, cands if use_white else None, ys if use_white else None)
    return est / tint_gains(r["tint"]), r


def tint_of(lc_along=0.0, lc_across=0.0):
    return lc_along * torch.tensor(SKIN_BAND["main"]) + lc_across * torch.tensor(SKIN_BAND["cross"])


LIGHTS = {"neutral": tint_of(), "warm lamp 3500 K": tint_of(-0.97), "purple stage": tint_of(0.48, 1.39),
          "green cast": tint_of(-0.05, -0.31)}
SKINS = {"light": (0.15, 0.40), "medium": (0.0, 0.20), "dark": (-0.40, 0.06)}

if __name__ == "__main__":
    torch.set_num_threads(4)          # leave the rest of the CPU to whatever else is running
    ok = True
    print("1. colour per point, up to the overall tint (median distance in log colour ratios)")
    S = scene(*SKINS["medium"], LIGHTS["purple stage"], seed=1)
    e_sh = chroma_err(fit(S, True), S["alb"]); e_flat = chroma_err(fit(S, False), S["alb"])
    print(f"   light on normals {e_sh:.3f}   one gain per frame {e_flat:.3f}")
    ok &= e_sh < 0.7 * e_flat
    print("2. skin and white top after the overall tint (distance to their daylight colour)")
    for li, (lname, tint) in enumerate(LIGHTS.items()):
        for si, (sname, (along, y)) in enumerate(SKINS.items()):
            S = scene(along, y, tint, seed=10 * li + si + 2)
            est = fit(S, True)
            true_skin = log_chroma(S["alb"][S["part"] == 0].mean(0))
            raw = float((log_chroma(est[S["part"] == 0].mean(0)) - true_skin).norm())
            line = f"   {lname:17s} {sname:6s} skin {raw:.2f} ->"
            for use_white in (False, True):
                day, r = daylight(est, S, use_white)
                d = log_chroma(day[S["part"] == 0].mean(0)) - true_skin
                al, ac = float(d @ torch.tensor(SKIN_BAND["main"])), float(d @ torch.tensor(SKIN_BAND["cross"]))
                ew = float((log_chroma(day[S["part"] == 1].mean(0)) - log_chroma(S["alb"][S["part"] == 1].mean(0))).norm())
                line += (f"  {'skin+white' if use_white else 'skin only'}: {abs(al):.2f} warm-cool, {abs(ac):.2f} "
                         f"green-magenta, top {ew:.2f}{'' if r['agree'] else ' (cues disagree)'} |")
                # skin alone can't tell warmer light from darker skin; it must fix green-magenta
                ok &= (abs(ac) < 0.1) if not use_white else (math.hypot(al, ac) < 0.12)
            print(line)
    print("PASS" if ok else "FAIL")
