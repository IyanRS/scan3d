"""Colour without the light.

A pixel is roughly (the surface's own colour) x (the light reaching it). The avatar keeps
one colour per disc for the whole video; this module supplies the other factor and the
pieces that pin down what neither factor can tell apart on its own:

* Light per frame on the surface normals: second-order spherical harmonics, 9 numbers per
  colour channel, evaluated at each pixel's normal. A coloured light from one side tints
  the surfaces facing it, which a correction over the flat picture can't express.
* Light and colour multiply in linear light, so the video's gamma-encoded values are
  decoded first; the loss is still taken on encoded values, where errors are perceptually
  even. Overexposed channels say nothing about colour and are left out, and a channel that
  got almost no light (green under a purple light) counts less.
* What's left ambiguous is one overall tint: warm light on neutral skin and neutral light
  on warm skin give the same pictures. Two cues settle it (`overall_tint`):
  - real skin colour: the body's average skin colour has to land where real people's skin
    lands in daylight (`SKIN_BAND`, measured on 2,107 people);
  - a white reference: the brightest, nearly colourless surface (a white shirt, say) is
    taken to be white, if there is one.

Colours here are linear sRGB with the D65 white, i.e. how a surface looks in daylight.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .sapiens import CLASSES, CLOTH_IDS, HAIR_IDS

# --- encoding ----------------------------------------------------------------------------

def to_linear(c):
    """sRGB-encoded values in [0, 1] to linear light."""
    return torch.where(c <= 0.04045, c / 12.92, ((c.clamp(min=0) + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    """Linear light to sRGB-encoded values (the slope near black is capped for stable gradients)."""
    c = c.clamp(min=0)
    return torch.where(c <= 0.0031308, 12.92 * c, 1.055 * c.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)


CLIP = 0.98          # encoded value from which a channel counts as overexposed
DIM = 0.01           # linear value under which a channel's colour is mostly noise


def channel_weight(obs):
    """Per-channel weight of an observed sRGB-encoded image (...,3): 0 where overexposed, ramping
    down in channels that received almost no light."""
    lin = to_linear(obs)
    return (obs < CLIP).float() * (lin / DIM).clamp(max=1.0)


# --- light per frame on the normals ----------------------------------------------------------

SH_C = (0.282095, 0.488603, 1.092548, 0.315392, 0.546274)


def sh_basis(n):
    """Real spherical harmonics up to second order at unit normals (...,3) -> (...,9)."""
    x, y, z = n.unbind(-1)
    c0, c1, c2, c3, c4 = SH_C
    return torch.stack([torch.full_like(x, c0), c1 * y, c1 * z, c1 * x, c2 * x * y, c2 * y * z,
                        c3 * (3 * z * z - 1), c2 * x * z, c4 * (x * x - y * y)], -1)


def sh_neutral(n_frames, dev=None):
    """Lights that leave colours as they are: (n,3,9) with only the constant term."""
    sh = torch.zeros(n_frames, 3, 9, device=dev)
    sh[:, :, 0] = 1 / SH_C[0]
    return sh


def shading(n, sh):
    """Light reaching surfaces with normals n (...,3) under one frame's light sh (3,9) -> (...,3)."""
    return (sh_basis(n) @ sh.T).clamp(min=0)


def sh_prior(sh):
    """Keep the direction-dependent part of each frame's light modest relative to its constant part,
    so the light explains broad shading and leaves the detail to the surface."""
    dc = sh[..., :1].abs().clamp(min=1e-3)
    return ((sh[..., 1:4] / dc) ** 2).sum(-1).mean() + 4 * ((sh[..., 4:] / dc) ** 2).sum(-1).mean()


# --- the overall tint --------------------------------------------------------------------------
# A tint is a pair of log colour ratios (ln R/G, ln B/G): a light's colour, or how far a surface's
# colour is from white. Lighting multiplies colours, so it adds a constant tint to every surface.

def log_chroma(rgb):
    """Linear RGB (...,3) -> (ln R/G, ln B/G)."""
    rgb = rgb.clamp(min=1e-6)
    return torch.stack([torch.log(rgb[..., 0] / rgb[..., 1]), torch.log(rgb[..., 2] / rgb[..., 1])], -1)


def tint_gains(t):
    """The per-channel factors of tint t, scaled to keep brightness (Rec.709 luminance) unchanged."""
    t = torch.as_tensor(t, dtype=torch.float32)
    g = torch.stack([torch.exp(t[..., 0]), torch.ones_like(t[..., 0]), torch.exp(t[..., 1])], -1)
    return g / (g @ torch.tensor([0.2126, 0.7152, 0.0722]))[..., None]


# Skin colour in daylight, from the International Skin Spectra Archive (Lu et al., Scientific
# Data 12:487, 2025; doi:10.1038/s41597-025-04857-5): 15,256 spectrometer readings of 2,107
# people in eight groups, D65, converted to linear sRGB. Only these derived numbers are used.
# Coordinates: log colour ratios relative to MEAN, along MAIN (warm -> cool) and CROSS
# (green -> magenta). One person's average skin falls in along [-0.29, 0.20] and across
# [-0.12, 0.18] (1st-99th percentile); darker skin reaches along -0.54 in the African group,
# which the authors call under-represented, hence the wider warm end below. Across the band
# people differ little (sd 0.062, group medians -0.05 to +0.07); along it, skin tone and a
# warmer or cooler light look alike, so any place inside the band is taken as plausible.
SKIN_BAND = dict(mean=(0.527, -0.401), main=(-0.584, 0.812), cross=(0.812, 0.584),
                 along=(-0.60, 0.25), across=(-0.15, 0.20), across_sd=0.07)
# skin classes whose colour is the person's skin tone (not lips, teeth or tongue)
TONE_IDS = [i for i in range(1, len(CLASSES))
            if i not in CLOTH_IDS + HAIR_IDS
            and CLASSES[i] not in ("Lower_Lip", "Upper_Lip", "Lower_Teeth", "Upper_Teeth", "Tongue")]

SKIN_SOFT = 0.05     # how sharply the ends of the skin band are enforced (log-ratio units)
LIGHT_SD = 0.6       # spread of overall light tints in videos (camera usually balanced for the scene)
WHITE_SD = 0.06      # how far from neutral a "white" surface may be (optical brighteners, dye)
WHITE_SKIN_TOL = 0.1  # a candidate is white or grey only if taking it as such leaves the skin plausible
WHITE_MIN_Y = 0.5    # ... and it isn't darker than half the skin (near-black dyes are tinted, and noisy)


def band_coords(lc):
    """Log colour ratios (...,2) -> (along, across) skin band coordinates."""
    b = SKIN_BAND
    d = lc - torch.tensor(b["mean"], dtype=lc.dtype, device=lc.device)
    return torch.stack([d @ torch.tensor(b["main"], dtype=lc.dtype, device=lc.device),
                        d @ torch.tensor(b["cross"], dtype=lc.dtype, device=lc.device)], -1)


def band_distance(lc):
    """How far log colour ratios (...,2) are outside the skin band; 0 inside."""
    ac = band_coords(lc)
    b = SKIN_BAND
    lo = torch.tensor([b["along"][0], b["across"][0]], dtype=lc.dtype, device=lc.device)
    hi = torch.tensor([b["along"][1], b["across"][1]], dtype=lc.dtype, device=lc.device)
    return (torch.relu(lo - ac) + torch.relu(ac - hi)).norm(dim=-1)


def skin_energy(lc):
    """How implausible log colour ratios (...,2) are as someone's average skin colour in daylight:
    flat along the band between its ends (skin tone), a narrow spread across it."""
    ac = band_coords(lc)
    b = SKIN_BAND
    out = torch.relu(b["along"][0] - ac[..., 0]) + torch.relu(ac[..., 0] - b["along"][1])
    return (out / SKIN_SOFT) ** 2 + (ac[..., 1] / b["across_sd"]) ** 2


def overall_tint(skin_rgb, white_rgb=None, white_y=None, step=0.01, span=2.5):
    """The overall light tint t that best explains the colours found, with how each cue voted.

    skin_rgb: the person's average skin colour (linear RGB, light still in it).
    white_rgb: candidate white or grey surfaces (k,3), brightest first, with their luminance
    white_y (k,) relative to the skin's. Returns dict(tint, skin_only, white, agree, note).
    Every colour divided by tint_gains(tint) is then the colour in daylight."""
    g = torch.arange(-span, span + step / 2, step)
    T = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)        # candidate tints
    s = log_chroma(torch.as_tensor(skin_rgb, dtype=torch.float32))
    e_light = (T ** 2).sum(-1) / LIGHT_SD ** 2
    e_skin = skin_energy(s - T)
    e = e_light + e_skin
    t_skin = T[e.argmin()]
    out = dict(skin_only=t_skin, white=None, agree=True, note="no white surface found; tint from skin colour")
    if white_rgb is not None and len(white_rgb):
        w = log_chroma(torch.as_tensor(white_rgb, dtype=torch.float32).reshape(-1, 3))
        y = torch.as_tensor(white_y, dtype=torch.float32).reshape(-1)
        ok = (band_distance(s - w) < WHITE_SKIN_TOL) & (y > WHITE_MIN_Y)
        if ok.any():
            i = int(ok.nonzero()[0])                 # the brightest candidate that passes
            e_white = ((w[i] - T) ** 2).sum(-1) / WHITE_SD ** 2
            e = e + e_white
            out["white"] = i
            disagree = float(e_skin[e.argmin()]) > 9.0           # white puts the skin 3 sd off
            out["agree"] = not disagree
            out["note"] = (f"white reference: candidate {i}" + ("" if not disagree else
                           "; it disagrees with the skin colour (mixed light, or a coloured 'white')"))
    out["tint"] = T[e.argmin()]
    return out
