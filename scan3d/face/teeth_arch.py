"""Finds the arch on which the gaps between the upper teeth fall in the same places from every side, without saying which
tooth is which, and reads the first teeth off it."""
import numpy as np
import torch

from . import mouth_parts as mp
from . import teeth_shape as ts
from .common import T32
from .teeth_fit import N, PX, smooth

NS, LIM = 281, 28.0                                  # samples along the arch, and how far it is followed, mm
sl = torch.linspace(-LIM, LIM, NS, device="cuda")
STEP = 2 * LIM / (NS - 1)


def gs(x, sg):
    n = int(3 * sg) + 1
    g = torch.exp(-torch.arange(-n, n + 1, device="cuda").float() ** 2 / 2 / sg ** 2)
    return torch.nn.functional.conv1d(x[:, None], (g / g.sum())[None, None], padding=n)[:, 0]


class Unroll:
    """All in head mm, tooth size not assumed."""

    def __init__(self, v, up=True, p=None):
        self.v, self.up = v, up
        self.m = v.m * (v.up if up else 1 - v.up)
        self.dy = v.x0[:, 1] if up else 0 * v.x0[:, 1]
        self.ed = (p[2] - 1.5 - 42.7) if up else (p[7] + .3 - 42.7)
        self.w = v.area.sqrt() * T32(np.clip(v.q, .8, 3.5))
        ax = v.R[:, 2]
        yaw = torch.atan2(-ax[:, 0], -ax[:, 2]) * 180 / np.pi
        near = torch.exp(-((yaw[:, None] - yaw[None]) / 15) ** 2) @ self.w
        self.w = self.w / near.sqrt()
        self.yaw = yaw
        im = torch.cat([(v.lum * self.m)[:, None], self.m[:, None]], 1)
        self.im = smooth(im, .12 * PX)

    def strip(self, a, b, z, lean=12., ys=None, tail=5.0):
        v = self.v
        x, zz, an = ts.arch(torch.tensor(float(a), device="cuda"), torch.tensor(float(b), device="cuda"), sl)
        ys = torch.linspace(.6, 5.5, 11, device="cuda") if ys is None else ys
        L = np.radians(lean) * torch.exp(-(sl / 20) ** 2)
        sg = 1. if self.up else -1.
        y = ys[:, None]
        P = torch.stack([x - an.sin() * y * L.sin(), sg * y.expand(-1, NS), zz - an.cos() * y * L.sin()],
            2) + T32([0, self.ed, 48. + z])
        P = P[None].expand(len(v.ids), -1, -1, -1).clone()
        P[..., 1] += self.dy[:, None, None]
        P = P * 1e-3
        nr = torch.stack([an.sin(), 0 * an, an.cos()], 1)[None].expand(len(v.ids), -1, -1)
        if not self.up:
            J = v.J
            P = torch.einsum("nij,nabj->nabi", v.Rj, P - J) + J + v.slide[:, None, None]
            nr = torch.einsum("nij,naj->nai", v.Rj, nr)
        C = torch.einsum("nij,nabj->nabi", v.R, P) + v.t[:, None, None]
        q = v.f[:, None, None, None] * C[..., :2] / C[..., 2:] + v.pp[:, None, None] - v.c[:, None, None]
        uv = torch.stack([(q * v.a[:, None, None]).sum(3), -(q * v.n[:, None, None]).sum(3)],
            3) / v.k[:, None, None, None] / N * 2
        o = torch.nn.functional.grid_sample(self.im, uv, align_corners=False)
        face = -torch.einsum("nij,naj->nai", v.R, nr)[..., 2]
        return o[:, 0], o[:, 1], face

    def prof(self, *k):
        """One line per shot: brightness along the arch against its own surroundings, and how far it can be trusted."""
        g, m, face = self.strip(*k)
        w = m.sum(1)
        f = g.sum(1) / w.clamp_min(.3)
        W = (w / 5).clamp(0, 1) * ((face - .2) / .4).clamp(0, 1)
        W = torch.where(W > .15, W, 0 * W)
        r = f * W
        b = gs(r, 2.2 / STEP) / gs(W, 2.2 / STEP).clamp_min(.05)
        h = (f / b.clamp_min(.05)).clamp(.2, 2).log()
        h = h.clamp(-.8, .4)
        return gs(h * W, .35 / STEP) / gs(W, .35 / STEP).clamp_min(.05), W

    def agree(self, k, it=3, slide=2.2, full=False):
        """How well each shot is foretold by the others; each may slide a little."""
        h, W = self.prof(*k)
        n = len(h)
        w = W * self.w[:, None]
        lag = torch.arange(-int(slide / STEP), int(slide / STEP) + 1, device="cuda")
        H = torch.stack([torch.roll(h, int(a), 1) for a in lag])
        V = torch.stack([torch.roll(w, int(a), 1) for a in lag])
        j = torch.full((n,), len(lag) // 2, device="cuda")
        ix = torch.arange(n, device="cuda")
        pen = .15 * (lag * STEP / 1.2) ** 2
        for t in range(it + 1):
            hh, ww = H[j, ix], V[j, ix]
            A, B = (hh * ww).sum(0), ww.sum(0)
            c = (A - hh * ww) / (B - ww).clamp_min(.3) * ((B - ww) > .5)
            num = (V * H * c[None]).sum(2)
            e = (V * c[None] ** 2).sum(2)
            d = (V * H ** 2).sum(2)
            r = num / (e * d).sqrt().clamp_min(1e-4)
            if t < it:
                j = (r - pen[:, None]).argmax(0)
        r = r[j, ix]
        wt = d[j, ix].sqrt() * (r > -.5)
        raw = r
        r = r - pen[j]
        sc = float((r * wt).sum() / wt.sum())
        return (sc, raw, lag[j] * STEP, A / B.clamp_min(.3), hh, ww) if full else sc


def search(U, say=print):
    R = []
    with torch.no_grad():
        for a in (18, 21, 24, 28, 33):
            for B in (22, 30, 42, 60, 90, 130):
                for z in np.arange(-6, 15, 1.):
                    R.append((U.agree((a, B, z)), a, B, float(z)))
    R.sort(key=lambda r: -r[0])
    best = {}
    for r in R:
        best.setdefault(r[3], r)
    say("  agreement of shots, half-width, depth, forward:", [(round(r[0], 3), *r[1:]) for r in R[:6]])
    say("  best for each forward position:", {z: round(best[z][0], 3) for z in sorted(best)})
    pick = [R[0]]
    for r in R:
        if all(abs(r[3] - q[3]) >= 2 for q in pick) and len(pick) < 3:
            pick.append(r)
    return pick


def near(U, zs):
    o = []
    with torch.no_grad():
        for z in zs:
            o.append(max((U.agree((a, B, z)), a, B, z) for a in (18, 21, 24, 28, 33) for B in (22, 30, 42, 60, 90)))
    return o


def edges(c, w, up, n=3):
    """Reads tooth edges off the shared strip: each dark dip should be an edge, widths near average ones times one common size.
    Returns (size, middle, edges out to the right side, edges to the left side)."""
    W0 = (mp.UP if up else mp.LO)[:, 0]
    ds = .2
    g = np.arange(-LIM, LIM + 1e-6, ds)
    ss = np.linspace(-LIM, LIM, NS)
    dip = np.interp(g, ss, np.clip(-(c - np.median(c)), 0, .5) * np.clip(w / np.percentile(w, 40), 0, 1))
    dip = np.maximum(dip, 0)
    best = None
    at = lambda x: np.clip(np.round((x + LIM) / ds).astype(int), 0, len(g) - 1)
    for sc in np.arange(.8, 1.45, .05):
        side = {}
        for sd in (-1, 1):
            V = np.zeros(len(g))
            K = []
            # value of having edge k-1 at g: best edge k beyond it
            for k in range(n - 1, -1, -1):
                w0 = sc * W0[k]
                off = np.arange(int(round(w0 * .62 / ds)), int(round(w0 * 1.6 / ds)) + 1)
                pr = .035 * (np.log(off * ds / w0) / .13) ** 2
                to = np.arange(len(g))[:, None] + sd * off[None]
                ok = (to >= 0) & (to < len(g))
                t2 = to.clip(0, len(g) - 1)
                q = np.where(ok, dip[t2] + V[t2], 0) - pr[None]
                j = q.argmax(1)
                K.append(t2[np.arange(len(g)), j])
                V = q.max(1)
            side[sd] = (V, K[::-1])
        tot = side[-1][0] + side[1][0] + 1.0 * dip - .03 * (g / 1.5) ** 2 - .03 * ((sc - 1.0) / .15) ** 2
        i = tot.argmax()
        if best is None or tot[i] > best[0]:
            E = {}
            for sd in (-1, 1):
                j = i
                E[sd] = []
                for k in range(n):
                    j = side[sd][1][k][j]
                    E[sd].append(g[j])
            best = (tot[i], sc, g[i], np.array(E[-1]), np.array(E[1]))
    return best[1:]


def start(U, cand, p, up, say=print):
    """Teeth and shot shifts to start the fit from."""
    with torch.no_grad():
        sc_, r, lag, c, hh, ww = U.agree(cand[1:], full=True)
    size, mid, er, el = edges(c.cpu().numpy(), ww.sum(0).cpu().numpy(), up)
    a, B, z = cand[1:]
    p = p.copy()
    d = np.zeros((28, 11))
    W0 = (mp.UP if up else mp.LO)[:, 0]
    o = 0 if up else 14
    gap = .5
    for sd, e in ((-1, er), (1, el)):
        w = np.abs(np.diff(np.r_[mid, e]))
        for k in range(len(w)):
            t = o + (6 - k if sd < 0 else 7 + k)
            d[t, 6] = np.log(max(w[k] - gap, 2.) / (size * W0[k]))
            d[t, 0] = gap / size if k else gap / size / 2
    assert np.isfinite(d).all()
    p[0] = size
    i = 2 if up else 7
    p[i + 1] = z + (0 if up else 2.4) - (0 if up else 0)
    p[i + 2] = a / size / (29.5 if up else 26.5)
    g = np.zeros(2)
    g[0 if up else 1] = B / size - (50 if up else 47)
    p[1] = mid if up else p[1]
    say(f"  arch half-width {a}, depth {B}, forward {z}, agreement {sc_:.3f}: size {size:.2f}, middle {mid:+.1f}, widths right "
        f"{np.abs(np.diff(np.r_[mid, er])).round(1)}, left {np.diff(np.r_[mid, el]).round(1)}")
    x = np.zeros((len(U.v.ids), 12))
    f = (hh.abs() * 0 + ww)
    cen = ((f * sl).sum(1) / f.sum(1).clamp_min(1e-3))
    an = ts.arch(torch.tensor(float(a), device="cuda"), torch.tensor(float(B), device="cuda"), cen)[2]
    j = 0 if up else 6
    L = lag
    x[:, j] = (-L * an.cos()).cpu().numpy()
    x[:, j + 2] = (L * an.sin()).cpu().numpy()
    x[:, 1] = U.dy.cpu().numpy() if up else 0
    return p, d, g, x, (c.cpu().numpy(), ww.sum(0).cpu().numpy(), mid, er, el)
