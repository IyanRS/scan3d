"""Teeth with their own size, gaps, turn, lean and corner shape, differentiable. Same layout as mouth_parts.build."""
import numpy as np
import torch

from . import mouth_parts as mp
from .mouth_parts import LO, NU, NV, UP


PAR = ["gap", "fwd", "long", "twist", "lean", "tip", "wide", "neck", "round_in", "round_out", "slant"]
LOOSE = np.array([.9, 1.2, 1.5, 14, 7, 8, .18, .25, .5, .5, .7])
GLOB = ["up_deep", "lo_deep"]
dv = "cuda"
t_ = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dv)
I14 = [6 - k if k < 7 else k - 7 for k in range(14)]
SD = np.array([-1.] * 7 + [1.] * 7)
_v = np.linspace(0, 1, NV + 1)
_u = np.arange(NU) / NU * 2 * np.pi


def _prof(kind):
    return (np.interp(_v, [0, .2, .6, .85, 1], [.74, .84, 1.0, .99, .95]) if kind != 1 else np.interp(_v,
        [0, .2, .55, .75, 1], [.76, .87, 1, .86, .36])), {0: np.interp(_v, [0, .25, .7, 1], [.95, 1, .5, .24]),
        1: np.interp(_v, [0, .25, .7, 1], [.95, 1, .68, .28])}.get(int(kind), np.interp(_v, [0, .3, .8, 1],
        [.92, 1, .92, .74]))


TAB = np.concatenate([UP[I14], LO[I14]])
WI, DE = (t_(np.stack([_prof(k)[j] for k in TAB[:, 3]])) for j in range(2))
W0, H0, D0 = (t_(TAB[:, j]) for j in range(3))
KI = TAB[:, 3]
SDT = t_(np.r_[SD, SD])
V_ = t_(_v)[None, :, None]
PW = t_(np.where(KI == 0, 2 / 2.9, 2 / 2.6))
RB = t_(np.where(KI == 0, .28, .4))
CU, SU = t_(np.cos(_u)), t_(np.sin(_u))
FACE = t_(np.interp(_v, [0, .35, 1], [.90, 1.0, .72]))
DROP = t_(np.array([[0, .8, .1, .5, .9, 1.3, 1.8][i] for i in I14] + [[0, 0, -.3, .2, .6, 1.0, 1.4][i] for i in I14]))
INC = t_(KI == 0)
rx = lambda a: torch.stack([torch.stack([torch.ones_like(a), 0 * a, 0 * a],
    -1), torch.stack([0 * a, a.cos(), a.sin()], -1), torch.stack([0 * a, -a.sin(), a.cos()], -1)], -2)
ry = lambda a: torch.stack([torch.stack([a.cos(), 0 * a, a.sin()],
    -1), torch.stack([0 * a, torch.ones_like(a), 0 * a], -1), torch.stack([-a.sin(), 0 * a, a.cos()], -1)], -2)
rz = lambda a: torch.stack([torch.stack([a.cos(), -a.sin(), 0 * a], -1), torch.stack([a.sin(), a.cos(), 0 * a],
    -1), torch.stack([0 * a, 0 * a, torch.ones_like(a)], -1)], -2)
RAD = np.pi / 180
TC, TS = t_(np.cos(np.arange(14) / 14 * 2 * np.pi)), t_(np.sin(np.arange(14) / 14 * 2 * np.pi))


def crowns(d):
    w = W0 * d[:, 6].exp() * .985
    h = H0 + d[:, 2]
    D = D0
    rm, ro = d[:, 8], d[:, 9]
    ts = (.80 - .3 * ((rm + ro) / 2)).clamp(.3, .93)[:, None, None]
    tip = ((V_ - ts) / (1 - ts)).clamp(0, 1)
    rnd = (1 - tip ** 2 * .97).clamp_min(1e-4).sqrt()
    wide = WI * (1 - d[:, 7:8] * (.6 - V_[:, :, 0]).clamp_min(0) / .6)
    # +1 at the side away from the middle
    cx = CU.sign() * CU.abs().clamp_min(1e-6) ** PW[:, None]
    sx = SU.sign() * SU.abs().clamp_min(1e-6) ** PW[:, None]
    out = cx * SDT[:, None]
    mix = ((out + 1) / 2)[:, None]
    mix = mix * mix * (3 - 2 * mix)
    rw = (RB[:, None, None] + .5 * (rm[:, None, None] * (1 - mix) + ro[:, None, None] * mix)).clamp(.03, .97)
    x = cx[:, None] * (w / 2)[:, None, None] * wide[:, :, None] * (1 - (1 - rnd) * rw)
    dz = (D / 2)[:, None, None] * DE[:, :, None] * (1 - (1 - rnd) * .75)
    z = sx[:, None] * dz - dz + (D / 2)[:, None, None] * FACE[None, :, None]
    rel = x / (w / 2)[:, None, None]
    y = -h[:, None, None] * V_ + h[:, None, None] * .035 * tip * rel ** 2 * INC[:, None, None] + d[:, 10][:, None,
        None] * tip * rel * SDT[:, None, None]
    return torch.stack([x, y.expand_as(x), z - (D / 2)[:, None, None]], 3), w, h, rel


def arch(a, b, l):
    th = torch.linspace(0, 1.45, 400, device=dv)
    X, Z = a * th.sin(), -b * (1 - th.cos())
    s = torch.cat([torch.zeros(1, device=dv), torch.cumsum(torch.hypot(X.diff(), Z.diff()), 0)])
    L = l.abs()

    def at(q):
        k = torch.searchsorted(s.detach(), q.detach().contiguous()).clamp(1, 399)
        f = (q - s[k - 1]) / (s[k] - s[k - 1])
        return X[k - 1] + f * (X[k] - X[k - 1]), Z[k - 1] + f * (Z[k] - Z[k - 1])
    x, z = at(L)
    x2, z2 = at(L + .2)
    sg = torch.where(l < 0, -1., 1.)
    return x * sg, z, torch.atan2(-(z2 - z), x2 - x) * sg


_F = None


def faces():
    global _F
    if _F is None:
        n1 = (NV + 1) * NU + 1
        f = [np.array(mp.tri_rings(NV + 1, NU, 0) + [[NV * NU + j, n1 - 1, NV * NU + (j + 1) % NU] for j in range(
            NU)])]
        f = np.concatenate([f[0] + k * n1 for k in range(14)])
        g = np.array(mp.tri_rings(85, 14, 14 * n1))
        _F = np.concatenate([f, g]), 14 * n1, 85 * 14
    return _F


def build(p, d, g=None, anchor=(0, -.0427, .0480)):
    """p (12) as mouth_parts.NAMES, d (28,11) as PAR, g (2) mm of extra arch depth. Teeth and gums, upper then lower: (vertices m,
    across -1..1)."""
    q = dict(zip(mp.NAMES, p))
    C, w, h, rel = crowns(d)
    out, across = [], []
    for up in (True, False):
        k = "up" if up else "lo"
        sl = slice(0, 14) if up else slice(14, 28)
        dd, ww, P = d[sl], w[sl], C[sl]
        o = torch.tensor([7, 8, 9, 10, 11, 12, 13], device=dv)
        half = lambda ix: (ww[ix] / .985 + dd[ix, 0]).cumsum(0) - ww[ix] / .985 / 2
        c = torch.cat([-half(torch.arange(6, -1, -1, device=dv)).flip(0), half(o)])
        x, z, an = arch((29.5 if up else 26.5) * q[k + "_wide"], (50. if up else 47.)
            + (0 if g is None else g[0 if up else 1]), c)
        s = SDT[:14]
        L = (q[k + "_lean"] * torch.exp(-(c / 22) ** 2) + dd[:, 5]) * RAD
        Pp = P + torch.stack([0 * h[sl], h[sl], 0 * h[sl]], 1)[:, None, None]
        R = ry(an + dd[:, 3] * s * RAD) @ rz(dd[:, 4] * s * RAD) @ rx(L)
        Pp = torch.einsum("kij,krnj->krni", R, Pp)
        T = torch.stack([x + an.sin() * dd[:, 1], DROP[sl] - dd[:, 2], z + an.cos() * dd[:, 1]], 1)
        Pp = Pp + T[:, None, None]
        tc = Pp[:, -1].mean(1)
        V = torch.cat([torch.cat([Pp.reshape(14, -1, 3), tc[:, None]], 1).reshape(-1, 3)])
        across.append(torch.cat([torch.cat([rel[sl].reshape(14, -1), torch.zeros(14, 1, device=dv)], 1).reshape(-1),
            torch.zeros(85 * 14, device=dv)]))
        A, B = Pp[:, 0].mean(1), Pp[:, 2].mean(1)
        sa = torch.cat([torch.zeros(1, device=dv), (A.diff(dim=0)).norm(dim=1).cumsum(0)]).detach()
        t = torch.linspace(0, 1, 85, device=dv) * sa[-1]
        i = torch.searchsorted(sa, t).clamp(1, 13)
        f = ((t - sa[i - 1]) / (sa[i] - sa[i - 1]))[:, None]
        Li = lambda Y: Y[i - 1] * (1 - f) + Y[i] * f
        Cc, E, dg = Li(A), Li(B), Li(D0[sl][:, None])[:, 0]
        near = (t[:, None] - sa).abs().amin(1) / 4
        ax = torch.nn.functional.normalize(Cc - E, dim=1)
        tg = torch.gradient(Cc, dim=0)[0]
        tg = tg / tg.norm(dim=1, keepdim=True)
        oo = torch.linalg.cross(ax, tg)
        oo = oo * oo[42, 2].sign().detach()
        dip = 1.2 + 1.3 * near.clamp(0, 1)
        cc_, ss_ = TC, TS
        G = (Cc[:, None] + oo[:, None] * (cc_[None] * (dg * .5 + .9)[:, None])[..., None] + ax[:, None]
            * (7 * ss_.clamp_min(0)[None] + dip[:, None] * ss_.clamp_max(0)[None])[..., None]).reshape(-1, 3)
        V = torch.cat([V, G])
        if not up:
            V = V * t_([1, -1, 1])
        tt = q[k + "_pitch"] * RAD
        V = V @ rx(-tt).T
        base = torch.stack([q["mid_x"], q[k + "_y"] + (-1.5 if up else .3), q[k + "_z"] + (0 if up else -2.4)]) + t_(
            anchor) * 1e3
        out.append((V * q["scale"] + base) * 1e-3)
    return out, across


def full(p, d, g=None, lift=4., back=0.):
    """As mouth_parts.build: also tongue and palate, numpy."""
    with torch.no_grad():
        (U, L), _ = build(t_(p), t_(d), None if g is None else t_(g))
    f, nt, ng = faces()
    q = dict(zip(mp.NAMES, p))
    g = np.zeros(2) if g is None else g
    a = np.array([0, -.0427, .0480])
    s = q["scale"] * 1e-3
    O = [[], [], [], [], []]
    n = 0
    for up, V in ((True, U.cpu().numpy().astype(float)), (False, L.cpu().numpy().astype(float))):
        k = "up" if up else "lo"
        ar = mp.Arch((29.5 if up else 26.5) * q[k + "_wide"], (50 if up else 47) + g[0 if up else 1])
        e, r, c = mp.palate(ar) if up else mp.tongue(ar, None, lift, back)
        t = np.radians(q[k + "_pitch"])
        e = e @ np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]).T if up else e
        base = a + np.array([q["mid_x"], q[k + "_y"] + (-1.5 if up else .3), q[k + "_z"] + (0 if up
            else -2.4)]) * 1e-3
        n1 = nt // 14
        O[0].append(np.r_[V, e * s + base])
        O[1].append(np.r_[f, np.array(mp.tri_rings(r, c, nt + ng, not up))] + n)
        O[2].append(np.r_[np.full(nt, 0), np.full(ng, 1), np.full(len(e), 3 if up else 2)])
        O[3].append(np.r_[np.repeat(np.arange(14), n1) + (0 if up else 14), np.full(ng + len(e), -1)])
        O[4].append(np.full(nt + ng + len(e), not up))
        n += nt + ng + len(e)
    return tuple(np.concatenate(o) for o in O)
