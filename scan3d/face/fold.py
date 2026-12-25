"""The fold of the upper lid. It is a line about half a millimetre wide that slides over the skin as the eye opens, so a skin map made of
many photos only keeps a smear of it. Here it has a place of its own on the skin (for each eye, along the lid, by how open the eye is),
and a profile across it that is the person's: how dark it is and how far the surface tilts, so that light falls into it as it should.
"""
from functools import lru_cache

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from . import eyelook
from .common import BALL, EPS, cu, lin

ACROSS = np.array([-4, -2.2, -1.2, -.6, -.25, 0, .25, .6, 1.2, 2.2, 4])    # mm above the fold
ALONG = np.array([-1, -.5, 0, .5, 1])                                     # inner to outer corner
OPEN = np.array([2., 5.5, 9.])                                            # mm between the lids
TILT = np.array([-1.2, -.6, 0, .6, 1.2])                                  # radians, up is more: where light is worked out beforehand
SMEAR = 2.                                        # mm: detail of the skin map finer than this is dropped beside the fold
TOP = 14.                                         # mm above the edge of the lid that a fold can still be
NA, NH, STEP = 20, 56, .25                         # skin above a lid straightened: columns, rows, mm per row
FIRST = 2.5, 9.                                   # mm above the edge where it is looked for


def above(p, i, e, box, N, on, ey):
    """Pixels of the skin above the upper lid: flat indices, mm above its edge, along, mm between the lids, how much each counts."""
    s = p.s
    q = p.C2[i, slice(*BALL[e])].mean(0)
    q = s.f[i] * q[:2] / q[2] + s.pp[i]
    gx = (np.arange(N) + .5) / N * box[2] - .5
    near = np.hypot(*np.meshgrid(gx + box[0] - q[0], gx + box[1] - q[1])) * s.mm(e)[i] < 28
    k = np.flatnonzero(near & on & ~ey)
    if not len(k):
        return None
    lid, away, along, opening, b, _, _ = eyelook.around(p, i, e, box, N, k)
    w = np.clip((TOP - away) / 3, 0, 1) * np.clip((1.4 - np.abs(along)) / .6, 0, 1) * (b[:, 2] > 0) * (lid == 0) * (away > 0)
    j = w > 0
    return (k[j], away[j], along[j], opening[j], w[j]) if j.any() else None


def tilted(n, up, a):
    """Normals n (m,3) turned by a radians towards up (3,), or away from it."""
    u = torch.nn.functional.normalize(up - (n @ up)[:, None] * n, dim=1)
    return n * np.cos(a) + u * np.sin(a)


def lights(p, i, e, box, N, k, n, sun):
    """Log light on skin pixels k for each tilt of the surface: (len(TILT), m, 3). n: normals of the drawing; sun: from Painter.sun."""
    at = p.points(i, box, N).reshape(-1, 3)[k]
    up = cu(p.rig.e[e]["B"][1])
    n = n.reshape(-1, 3)[k].to(up.dtype)
    return torch.stack([sun[0].shade(at, tilted(n, up, a), sun[1]) for a in TILT])


def plain(t, k, N, mm):
    """Skin colours t (N,N,3 log) at pixels k without what is finer than SMEAR; only skin of k counts. mm per pixel."""
    v, m = np.zeros((N, N, 3), np.float32), np.zeros((N, N), np.float32)
    y, x = np.divmod(k, N)
    v[y, x], m[y, x] = t.reshape(-1, 3)[torch.tensor(k, device="cuda")].cpu().numpy(), 1
    a, b, c, d = max(y.min() - 1, 0), y.max() + 2, max(x.min() - 1, 0), x.max() + 2
    g = lambda q: cv2.GaussianBlur(q[a:b, c:d], (0, 0), SMEAR / mm)
    v, m = g(v), g(m)
    return cu(v[y - a, x - c] / np.maximum(m[y - a, x - c], 1e-6)[:, None])


def table(tab, d, along, opening):
    """tab (ACROSS, ALONG, OPEN, 4) at mm above the fold, along the lid, by opening."""
    return eyelook.read3(tab, d, along, opening, (ACROSS, ALONG, OPEN))


def place(where, slip, slide, along, opening):
    """mm above the edge of the lid where the fold is. where (m,ALONG) of the eye of each pixel, slip (m,3) of its photo: how much
    higher, how much more so towards the outer corner, and towards both corners."""
    j, t = eyelook.at_knots(along, cu(ALONG))
    m = torch.arange(len(along), device=along.device)
    return where[m, j] * (1 - t) + where[m, j + 1] * t + slide * (opening - 6) / 4 \
        + slip[:, 0] + slip[:, 1] * along.clamp(-1, 1) + slip[:, 2] * (along.clamp(-1, 1) ** 2 - .33)


def rolled(along, opening):
    """How much of a fold there is on one eye, 0 to 1: the skin rolls up as the lid opens and
    is smooth when it is shut."""
    mid = along.abs() < .3
    o = opening[mid].median() if mid.any() else opening.max()
    return ((o + 1) / 4).clamp(.2, 1)


def between(lit, tilt):
    """Light at a tilt, from lit (len(TILT), m, 3)."""
    j, t = eyelook.at_knots(tilt, cu(TILT))
    m = torch.arange(len(tilt), device=tilt.device)
    return lit[j, m] * (1 - t)[:, None] + lit[j + 1, m] * t[:, None]


def shown(fine, smooth, lit, w, d, v):
    """Log skin colour and log light where the fold is d mm away and its table says v (m,4)."""
    n = ((4 - d.abs()) / 2.5).clamp(0, 1)
    n = w * n * n * (3 - 2 * n)
    return fine + (smooth - fine) * n[:, None] + v[:, :3] * w[:, None], between(lit, (v[:, 3] * w).clamp(TILT[0], TILT[-1]))


def lay(p, i, e, box, N, t, sh, n, on, ey, sun):
    """Puts the fold of eye e on a drawing: skin colours t and light sh (N,N,3), both log, in place."""
    if "fold" not in p.look or sun is None:
        return
    a = above(p, i, e, box, N, on.cpu().numpy(), ey.cpu().numpy())
    if a is None:
        return
    k, away, along, opening, w = a
    ix = torch.tensor(k, device="cuda")
    away, along, opening, w = (cu(v) for v in (away, along, opening, w))
    where, slip = (cu(v).expand(len(k), -1) for v in (p.look["where"]["LR".index(e)], p.slip[e][i]))
    d = away - place(where, slip, float(p.look["slide"]), along, opening)
    v = table(cu(p.look["fold"]), d, along, opening) * rolled(along, opening)
    T, S = t.reshape(-1, 3), sh.reshape(-1, 3)
    lit = lights(p, i, e, box, N, ix, n, sun)
    a, b = shown(T[ix].to(v.dtype), plain(t, k, N, p.s.mm(e)[i] * box[2] / N), lit, w, d, v)
    # only what the tilt changes: skin turned in beside the eyeball has a light of its own
    T[ix], S[ix] = a.to(T.dtype), S[ix] + (b - lit[len(TILT) // 2]).to(S.dtype)


class Strips(eyelook.Grid):
    """Photos of the skin above upper lids, with what the head draws there without a fold."""
    WIDE, HIGH, RES = 34., 20., .25

    def __init__(self, p, use):
        s = p.s
        self.p, self.use = p, use
        W, Hh = int(self.WIDE / self.RES), int(self.HIGH / self.RES)
        sun = lru_cache(1)(p.sun)                    # both eyes of a shot come one after the other
        I, D, lit = [], {k: [] for k in "pix w away along opening fine smooth low x y".split()}, []
        for a, (i, e) in enumerate(use):
            im, k = s.native(i)
            c = p.C2[i, slice(*BALL[e])].mean(0)
            q = s.f[i] * c[:2] / c[2] + s.pp[i]
            sd = self.WIDE / s.mm(e)[i]
            box = (q[0] - sd / 2, q[1] - sd * .68, sd)
            sc = sd * k / W
            A = np.float32([[sc, 0, box[0] * k + sc / 2 - .5], [0, sc, box[1] * k + sc / 2 - .5]])
            x = im.astype(np.float32)
            x = cv2.GaussianBlur(x, (0, 0), .4 * sc) if sc > 1 else x
            x = cv2.warpAffine(x, A, (W, W), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            I.append(np.log(lin(x[..., ::-1].clip(0, 255) / 255) + EPS)[:Hh])
            t, n, on, ey = p.layers(i, box, W)
            m = cv2.warpAffine(cv2.erode(p.mask[i].astype(np.uint8), np.ones((3, 3))), np.float32([[sd / W, 0, box[0] + .5 * sd / W - .5],
                [0, sd / W, box[1] + .5 * sd / W - .5]]), (W, W), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            r = above(p, i, e, box, W, on.cpu().numpy(), ey.cpu().numpy())
            if r is None:
                continue
            smooth = plain(t, r[0], W, self.RES)
            j = (r[1] > eyelook.RIM) & m.ravel()[r[0]] & (r[0] < W * Hh)
            ix = torch.tensor(r[0][j], device="cuda")
            y, x = np.divmod(r[0][j], W)
            low = np.clip((eyelook.REACH - r[1]) / 4, 0, 1) * np.clip((eyelook.LIDS[-1] + .1 - np.abs(r[2])) / .3, 0, 1)
            for f, v in zip(D, (np.stack([np.full(len(y), a), y, x]), r[4][j], r[1][j], r[2][j], r[3][j],
                    t.reshape(-1, 3)[ix].cpu().numpy(), smooth[torch.tensor(j, device="cuda")].cpu().numpy(), low[j],
                    x / W * 2 - 1, y / Hh * 2 - 1)):
                D[f].append(v)
            lit.append(lights(p, i, e, box, W, ix, n, sun(i)))
        self.I = cu(np.stack(I))
        self.pix = torch.tensor(np.concatenate(D.pop("pix"), 1), device="cuda")
        for k, v in D.items():
            setattr(self, k, cu(np.concatenate(v)))
        self.roll = torch.stack([rolled(self.along[j], self.opening[j]) if (j := self.pix[0] == a).any() else self.away.new_tensor(1.)
            for a in range(len(use))])
        self.lit = torch.cat(lit, 1).to(self.I.dtype)
        self.eye = torch.tensor(["LR".index(e) for _, e in use], device="cuda")
        # native pixels per mm tell a line this thin from a smear
        self.sure = cu([min(s.native(i)[1] / s.mm(e)[i] * .5, 1) ** 2 * s.face(e)[i] ** 2 for i, e in use])
        self.blur0 = cu([np.clip(.7 * s.mm(e)[i] / s.native(i)[1], .15, .8) for i, e in use])

    def unrolled(self):
        """The photos' brightness straightened along the lids: (n, mm above the edge, along) weighted sums and
        weights."""
        o, y, x = self.pix
        n, a, h = len(self.I), ((self.along + 1) / 2 * NA).long(), (self.away / STEP).long()
        ok = (a >= 0) & (a < NA) & (h < NH)
        k = (o * NH * NA + h * NA + a)[ok]
        add = lambda v: torch.zeros(n * NH * NA, device="cuda").index_add(0, k, v[ok].float()).view(n, NH, NA).cpu().numpy()
        return add(self.I.mean(3)[o, y, x] * self.w), add(self.w)

    def find(self, known=None):
        """Where the fold runs: a thin line, dark or the end of shade, with light skin just above it, seen over all eyes. Gives mm above the
        edge for each eye (L, R), how it slides with opening, and for each photo how much higher (mm) and more slanting (mm from
        the middle to the outer corner) it is there. known: the first two, if only the photos are asked for."""
        v, w = self.unrolled()
        n, al = len(v), (np.arange(NA) + .5) / NA * 2 - 1
        g = lambda q, sg: gaussian_filter1d(gaussian_filter1d(q, sg / STEP, axis=1), 1., axis=2)
        f = lambda sg: g(v, sg) / np.maximum(g(w, sg), 1e-3)
        a, up = np.where(g(w, .3) < .3, np.nan, f(.3)), int(1. / STEP)
        here = np.full_like(a, np.nan)
        over, under = a[:, up:-up] - a[:, 2 * up:], a[:, up:-up] - a[:, :-2 * up]
        here[:, up:-up] = np.minimum(over, .5 * over + .5 * under)
        here = np.clip(here, -.4, .4)
        hs, turns = np.arange(FIRST[0] - 1.5, FIRST[1] + 1.6, STEP), np.arange(-3, 3.1, .5)
        r = np.clip(((hs[:, None, None] + turns[:, None] * al) / STEP).astype(int), 0, NH - 1)
        q = np.where(np.abs(al) < .8, here[:, r, np.arange(NA)], np.nan)
        many = np.isfinite(q).sum(-1)
        C = np.nansum(q, -1) / np.maximum(many, NA // 3)                 # (n, hs, turns): the lower the more like a fold
        opening = self.mean(self.opening).cpu().numpy()
        eye, sure = self.eye.cpu().numpy(), self.sure.cpu().numpy()
        shift = np.arange(-6, 7)
        cost = .04 * (shift * STEP / .7) ** 2
        best = None
        for slide in np.arange(-3, 1.1, .5) if known is None else [float(known[1])]:
            at = slide * (opening - 6) / 4 / STEP
            k = np.arange(6, len(hs) - 6)
            j = np.clip((k[None, :, None] + at[:, None, None] + shift).round().astype(int), 0, len(hs) - 1)
            t = (C + .03 * turns ** 2)[np.arange(n)[:, None, None], j] + cost[:, None]                     # n, k, shift, turn
            e = t.min((2, 3)) * sure[:, None]
            t0 = np.stack([e[eye == a].sum(0) for a in (0, 1)])
            # two eyes of one face have their folds at much the same height
            both = t0[0][:, None] + t0[1][None] + .02 * sure.sum() * (hs[k][:, None] - hs[k]) ** 2 / 4
            u = np.unravel_index(both.argmin(), both.shape) if known is None else tuple(np.abs(hs[k] - h).argmin() for h in known[0])
            total = both[u] + .01 * sure.sum() * abs(slide)
            if best is None or total < best[0]:
                m = t[np.arange(n), np.array(u)[eye]].reshape(n, -1)
                z = m.argmin(1)
                best = total, hs[k][list(u)], slide, shift[z // len(turns)] * STEP, turns[z % len(turns)], m.min(1)
        return best[1:]


def fit(P, look, free=True, steps=300, eff=400., say=""):
    """Finds the fold in strips P: free: its place, profile and the look of the skin around it; else only where it is in each photo.
    Gives the look with it, and how the fold lies in each photo against that (n,3), see place."""
    o = P.pix[0]
    n = len(P.use)
    new = lambda *a: torch.zeros(*a, device="cuda", requires_grad=True)
    if free:
        h, slide, up, turn, clear = P.find()
        print(f"{say}fold first seen {h[0]:.1f} mm (left) and {h[1]:.1f} mm (right) above the lid, sliding {slide:+.1f} mm in 4 of opening")
        first = np.zeros((len(ACROSS), len(ALONG), len(OPEN), 4))
        first[..., :3] = -.4 * np.exp(-(ACROSS / .5) ** 2)[:, None, None, None]
        look = {**look, "fold": first, "where": np.repeat(h[:, None], len(ALONG), 1), "slide": np.array(slide)}
    get = lambda k: cu(look[k]).clone().requires_grad_(free)
    tab, where, slide, upper = get("fold"), get("where"), get("slide"), get("upper")
    upper0, where0 = upper.detach().clone(), where.detach().clone()
    slip, soften, tone, lean = new(n, 3), new(n), new(n, 3), new(n, 2)
    if not free:
        up, turn = P.find((look["where"][:, len(ALONG) // 2], look["slide"]))[2:4]
    slip.data[:, :2] = cu(np.stack([up, turn], 1))
    weight = P.sure
    if free:                                         # what a fold looks like is for those photos to say that show one
        weight = weight * cu(np.clip(-clear / .3, .15, 1) ** 2)
    weight = weight / weight.sort(descending=True)[0][:eyelook.BEST].mean()
    weight = weight.clamp(max=1)
    groups = [([slip], .02), ([soften], .03), ([tone, lean], .02)] + ([([tab], .02), ([where, slide], .02), ([upper], .01)] if free else [])
    opt = torch.optim.Adam([dict(params=a, lr=b) for a, b in groups])
    still = torch.zeros(n, 2, device="cuda")
    photo = P.seen(still)
    band = cu(np.stack([P.p.band[i, "LR".index(e), 0] for i, e in P.use]))[o]
    d2 = lambda t, a: t.diff(dim=a).diff(dim=a).pow(2).sum()
    # a line may be thin, but there are no ripples beside it
    STIFF = cu(np.where(np.abs(ACROSS[1:-1]) < .5, 1., 10.))
    # and it is a line: a lid that is dark all over is not the fold's doing
    WIDE = cu(np.clip(np.abs(ACROSS) - .5, 0, 1) * 20)
    for it in range(steps):
        for g, (_, lr) in zip(opt.param_groups, groups):
            g["lr"] = lr * min(1, 2 * (1 - it / steps))
        d = P.away - place(where[P.eye[o]], slip[o], slide, P.along, P.opening)
        a, b = shown(P.fine, P.smooth, P.lit, P.w, d, table(tab, d, P.along, P.opening) * P.roll[o, None])
        x = a + b + eyelook.banded(upper, P.away, P.along, P.opening, band) * P.low[:, None] \
            + tone[o] + (lean[o, 0] * P.x + lean[o, 1] * P.y)[:, None]
        x = P.as_blurred(x, (P.blur0 * soften.exp()).clamp(.1, 1.))
        data = P.mean(torch.log1p(((x - photo) / .2).pow(2)).mean(1))
        prior = (slip / cu([.5, 1., .7])).pow(2).sum() + ((soften - .2) / .5).pow(2).sum() \
            + (tone / .3).pow(2).sum() + (lean / .3).pow(2).sum()
        reg = 0
        if free:
            dark, tilt = tab[..., :3], tab[..., 3]
            reg = 2 * d2(tab, 1) + 2 * d2(tab, 2) + .5 * tab.pow(2).sum() \
                + (STIFF[:, None, None, None] * tab.diff(dim=0).diff(dim=0).pow(2)).sum() \
                + 20 * tab[-1].pow(2).sum() + (WIDE[:, None, None, None] * dark.pow(2)).sum() \
                + 40 * (dark - dark.mean(-1, keepdim=True)).pow(2).sum() + 10 * dark.clamp_min(0).pow(2).sum() + 10 * tilt.pow(2).sum() \
                + 3 * (upper - upper0).pow(2).sum() + 6 * d2(upper, 0) \
                + ((where - where0) / 1.5).pow(2).sum() + 4 * d2(where, 1) + (slide - float(look["slide"])).pow(2)
        # hair, hands and shade over the eye: what does not look like the rest is doubted
        trust = weight / (1 + (data.detach() / data.detach().median() / 1.5) ** 4)
        loss = eff * (trust * data).sum() + prior + reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not it:
            data0 = data.detach()
    m = lambda v: float(v.detach().median())
    print(f"{say}{n} lids, fold: misfit {m(data0):.3f} -> {m(data):.3f}; it lies {m(slip[:, 0].abs()):.2f} mm off its usual place")
    out = lambda v: v.detach().cpu().numpy().astype(float)
    if free:
        w, t = out(where), out(tab)
        print(f"{say}fold {w[0].round(1)} left, {w[1].round(1)} right, slides {float(slide.detach()):+.1f}; "
            f"darkest {t[..., :3].mean(-1).min():.2f}, tilt {np.degrees(t[..., 3].min()):.0f} to {np.degrees(t[..., 3].max()):.0f} degrees")
        look = {**look, "fold": t, "where": w, "slide": out(slide), "upper": out(upper)}
    return look, out(slip)


def seen(p, least=.45):
    """The eyes whose upper lid can be read: (shot, eye)."""
    return [(i, e) for i in range(p.s.N) for j, e in enumerate("LR") if p.s.face(e)[i] > least and p.seen[e][i]]


def learn(p, look, tag, free):
    """The fold of painter p's shots, free: found, else only placed. Gives the look and {eye: (N,3) mm}, see place."""
    slip = {e: np.zeros((p.s.N, 3)) for e in "LR"}
    use = seen(p)
    if use and (free or "fold" in look):
        look, v = fit(Strips(p, use), look, free=free, steps=300 if free else 120, say=f"{tag}: ")
        for a, (i, e) in enumerate(use):
            slip[e][i] = v[a]
    return look, slip
