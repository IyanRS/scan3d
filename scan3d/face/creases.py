"""Lines that come and go with the face: across a forehead when brows go up, between them when they are drawn together, beside a mouth that
smiles. A skin map made of all shots has at most a faint mean of them. Here they are relief: a few patterns of heights on the skin at rest,
the person's own, and how much of each a shot has. Light falls into them as into any relief, so the shot's light is needed to read them,
and what is learned from one light serves in another. How much of each belongs to which expression is learned too, for what is not seen."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch
from scipy.spatial import cKDTree

from . import fine
from .brows import STEP, between_eyes, blur, smooth
from .common import BALL, EPS, cu, gl, lin

# mm: the flat picture of the face, seen from the front
XS, YS = np.arange(-76, 76.1, STEP), np.arange(62, -90.1, -STEP)
FINE, COARSE = .7, 2.5                               # mm: lines are finer than the second and coarser than the first
MANY = 12                                            # patterns
DEEP, MOST = .25, .8                                 # mm: a usual depth, and the deepest a line gets
HOLLOW = 1.                                          # log darkness per 1/mm of bend: the bottom of a line sees less of the sky
SLIP = 1.2                                           # mm: how far lines may lie off in one shot
WIDE = 66.                                           # mm to either side of the middle that are looked at
LONG = 3.5                                           # mm: a line goes on this far (sd) either way; what does not is a mole or a speck
FROWN = 5.5, 21., .3, 2.5                            # mm: lines between brows lie this far from the middle, how high they reach, how
                                                     # deep they usually are, and by how much brows come down for that
SMEAR, GONE = 2., 1.                                 # mm: blur of a photo that shows no lines, and the blur that is told by
EYE, LIP = 15.5, 12.                                 # mm from the middle of an eyeball and from the lips that are left alone


def flat(X):
    """The resting head X on the flat picture: for its pixels the three drawn points of their face (H,W,3), shares in them (H,W,3,1), and
    how far these turn to the front (1: all the way, 0: nothing there)."""
    F, _, _ = fine.skin()
    q = cu((fine.rest(X) - between_eyes(X)) * 1e3)
    H, W = len(YS), len(XS)
    u = torch.stack([(q[:, 0] - XS[0] + STEP / 2) / (W * STEP) * 2 - 1, (YS[0] + STEP / 2 - q[:, 1]) / (H * STEP) * 2 - 1,
        -q[:, 2] / 300, torch.ones(len(q), device="cuda")], 1)
    r, _ = dr.rasterize(gl(), u[None].contiguous(), F, (H, W))
    v = F[(r[0, ..., 3] - 1).long().clamp_min(0)].long()
    b = torch.stack([r[0, ..., 0], r[0, ..., 1], 1 - r[0, ..., 0] - r[0, ..., 1]], 2)[..., None]
    n = torch.linalg.cross(q[v[..., 1]] - q[v[..., 0]], q[v[..., 2]] - q[v[..., 0]])
    return v, b, torch.where(r[0, ..., 3] > 0, torch.nn.functional.normalize(n, dim=2)[..., 2].clamp_min(0), 0.)


def places(X, P):
    """Where points P (...,3) of the resting head X fall on the flat picture, for grid_sample."""
    q = (P - cu(between_eyes(X))) * 1e3
    x, y = (q[..., 0] - XS[0] + STEP / 2) / (len(XS) * STEP), (YS[0] + STEP / 2 - q[..., 1]) / (len(YS) * STEP)
    return torch.stack([x, y], -1) * 2 - 1


def slopes(h):
    """Of heights h (n,H,W) in mm: slope to the head's left and up, and how much it bends upwards (1/mm)."""
    p = torch.nn.functional.pad(h[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    x, y = (p[:, 1:-1, 2:] - p[:, 1:-1, :-2]) / 2 / STEP, (p[:, :-2, 1:-1] - p[:, 2:, 1:-1]) / 2 / STEP
    return x, y, (p[:, 1:-1, 2:] + p[:, 1:-1, :-2] + p[:, :-2, 1:-1] + p[:, 2:, 1:-1] - 4 * h) / STEP ** 2


def tilted(n, x, y):
    """Normals n (m,3, head space) of skin with slopes x, y (m,)."""
    return torch.nn.functional.normalize(n - torch.stack([x, y, torch.zeros_like(x)], 1), dim=1)


def left_alone(p, X, v, b, parts):
    """Pixels of the flat picture that have hair, eyes or lips."""
    P = (cu(fine.rest(X))[v] * b).sum(2)
    m = torch.zeros(P.shape[:2], dtype=torch.bool, device="cuda")
    for e in "LR":
        m |= (P - cu(X[slice(*BALL[e])].mean(0))).norm(dim=2) < EYE * 1e-3
    m |= (torch.cdist(P.reshape(-1, 3), cu(X)[torch.cat(p.M.lips)]).min(1)[0] < LIP * 1e-3).view(m.shape)
    for S, g in parts:
        near, j = cKDTree(S.Q).query(P.reshape(-1, 3).cpu().numpy(), distance_upper_bound=.004)
        hair = g["share"] > .12 if "share" in g else g["dense"] > .02
        m |= torch.tensor(np.isfinite(near) & np.r_[hair, False][j], device="cuda").view(m.shape)
    return torch.nn.functional.max_pool2d(m[None, None].float(), 5, 1, 2)[0, 0] > 0


def crispness(p, res=.35):
    """Of every shot of painter p: how strong what is finer than a mm is in the photo of its face beside what is a few mm large, and how
    strong it would be with GONE mm of blur. Moving heads and lenses smear lines out: a photo without any may well have had some."""
    s, n = p.s, int(150 / res)

    def one(i):
        im, k = s.native(i)
        q, mm = (s.q[i][slice(*BALL["L"])].mean(0) + s.q[i][slice(*BALL["R"])].mean(0)) / 2, s.mm("L")[i]
        flat = lambda v, k, how: cv2.warpAffine(v, np.float32([[res / mm * k, 0, (q[0] + .5) * k - .5 - n / 2 * res / mm * k],
            [0, res / mm * k, (q[1] + .5) * k - .5 - n * .35 * res / mm * k]]), (n, n), flags=how | cv2.WARP_INVERSE_MAP)
        soft = lambda v, mm: cv2.GaussianBlur(v, (0, 0), mm / res)
        x, step = im.astype(np.float32), res / mm * k
        x = flat(cv2.GaussianBlur(x, (0, 0), .4 * step) if step > 1 else x, k, cv2.INTER_LINEAR)
        L = np.log(lin(x[..., ::-1].clip(0, 255) / 255) + EPS).mean(2).astype(np.float32)
        w = cv2.dilate(flat(p.mask[i].astype(np.uint8), 1, cv2.INTER_NEAREST), np.ones((25, 25)))      # eyes and brows too
        w = cv2.erode(w, np.ones((33, 33))).astype(np.float32)
        size = lambda v: np.sqrt((np.minimum(v ** 2, .25) * w).sum() / max(w.sum(), 1)) + 1e-4
        part = lambda L: size(L - soft(L, .8)) / size(soft(L, .8) - soft(L, 3.))
        return (part(L), part(soft(L, GONE))) if w.sum() > 500 else (0., 0.)
    with ThreadPoolExecutor(6) as ex:
        return np.array(list(ex.map(one, range(s.N)))).T


def blur_each(v, mm):
    """Pictures v (N,H,W), each blurred by its own mm (N,)."""
    r = int(3 * SMEAR / STEP) + 1
    k = torch.exp(-.5 * (torch.arange(-r, r + 1, device=v.device) * STEP / mm[:, None].clamp_min(.05)) ** 2)
    k = (k / k.sum(1, keepdim=True)).to(v.dtype)
    v = torch.nn.functional.pad(v[None], (r, r, r, r), mode="replicate")
    v = torch.nn.functional.conv2d(v, k[:, None, None], groups=len(k))
    return torch.nn.functional.conv2d(v, k[:, None, :, None], groups=len(k))[0]


class Shots:
    """What the shots of painter p (with its skin map) have on the flat picture that the drawing lacks: miss (N,H,W, log brightness), how
    much each pixel counts, how the light answers slopes of the skin to the left and up, and how blurred they are (mm)."""

    def __init__(self, p, parts, usual=None):
        """parts: the hair, left out. usual: how crisp this person's photos are, as found in others."""
        s, sample = p.s, torch.nn.functional.grid_sample
        self.p, X = p, s.X
        v, b, front = flat(X)
        front = front > .55
        P = (cu((fine.rest(X) - between_eyes(X)) * 1e3)[v] * b).sum(2)
        # ears and a nose do not fold, and what they lack is a matter of shape and shadow
        x, y = P[..., 0].abs(), P[..., 1]
        nose = (y < 6) & (y > -50) & (x < 14 + .3 * (6 - y))
        off = left_alone(p, X, v, b, parts) | ~front | (P[..., 0].abs() > WIDE) | nose
        at = lambda V: (V[v] * b).sum(2)
        self.high = torch.where(front, at(cu(fine.rest(X)))[..., 2], cu(-9.))
        miss, w, gx, gy = [], [], [], []
        for i in range(s.N):
            im, k = s.native(i)
            Y, C, n = (at(V) for V in p.finer(i))
            n = torch.nn.functional.normalize(n, dim=2)
            face = -((n @ cu(s.R[i]).T) * torch.nn.functional.normalize(C, dim=2)).sum(2)
            g = ((float(s.f[i]) * C[..., :2] / C[..., 2:] + cu(s.pp[i])) + .5) / 512 * 2 - 1
            read = lambda t: sample(t[None], g[None], align_corners=False)[0].permute(1, 2, 0)
            shown = (read(p.points(i, (0, 0, 512), 512).permute(2, 0, 1)) - Y).norm(dim=2) < .004
            t = p.layers(i, (0, 0, 512), 1024)[0].mean(2)
            L = np.log(lin(im[..., ::-1] / 255.) + EPS).astype(np.float32).mean(2)
            y = read(cu(cv2.GaussianBlur(L, (0, 0), max(.4 * k / s.mm("L")[i], .3)))[None])[..., 0]
            m = read(cu(cv2.erode(p.mask[i].astype(np.uint8), np.ones((5, 5))).astype(np.float32))[None])[..., 0] > .95
            ok = front & ~off & shown & m & (face > .3) & (g.abs() < .98).all(2) & (y > -4.6) & (y < -.15)
            light, x = p.sun(i, im)
            sh = [torch.zeros_like(y) for _ in range(3)]
            if ok.any():
                P, N = Y[ok], n[ok]
                zero = torch.zeros(len(P), device="cuda")
                use = torch.nonzero(x.amax(1) > 1e-3 * x.max())[:, 0]
                o = light.open(P, N, use)
                for a, (dx, dy) in zip(sh, ((0, 0), (.15, 0), (0, .15))):
                    a[ok] = (light.reach(P, tilted(N, zero + dx, zero + dy), use, o) @ x[use]).clamp_min(1e-3).log().mean(1).to(a.dtype)
            miss.append(y - read(t[None])[..., 0] - sh[0])
            gx.append((sh[1] - sh[0]) / .15)
            gy.append((sh[2] - sh[0]) / .15)
            w.append(ok * face)
        self.w, self.gx, self.gy = (torch.stack(a).float() for a in (w, gx, gy))
        self.miss = torch.stack(miss).float()
        # a line a millimetre wide wants two pixels per mm
        self.sure = cu([min(s.native(i)[1] / s.mm("L")[i] / 2, 1) ** 2 for i in range(s.N)]).float()
        r, gone = crispness(p)
        self.usual = usual or (np.median(r), np.median(gone[r >= np.median(r)]))
        crisp = cu(((r - self.usual[1]) / max(self.usual[0] - self.usual[1], 1e-3)).clip(0, 1)).float()
        self.soft, self.sure = (1 - crisp) * SMEAR, self.sure * crisp ** 2
        self.miss = self.miss - smooth(self.miss, (self.w > 0).float(), COARSE)
        # nothing is known of what hardly any shot shows
        self.fold = blur(((self.w > 0).sum(0) > 2)[None].float(), 2.5)[0].sub(.5).mul(2).clamp(0, 1)
        self.fold = self.fold ** 2 * (3 - 2 * self.fold)                             # no step where it ends

    def drawn(self, h, rest, slip):
        """What heights h (N,H,W) would add to the drawing, moved by slip (N,2,4,3) mm, and rest (H,W), what all shots lack alike."""
        x, y, bend = slopes(h)
        d = self.gx * x + self.gy * y - HOLLOW * bend + rest
        d = blur_each(d, self.soft)
        d = d - blur(d, COARSE)
        f = torch.nn.functional.interpolate(slip, size=d.shape[1:], mode="bicubic", align_corners=True).permute(0, 2, 3, 1)
        yy, xx = torch.meshgrid(*[(torch.arange(k, device="cuda") + .5) / k * 2 - 1 for k in d.shape[1:]], indexing="ij")
        g = torch.stack([xx, yy], 2) + f * 2 / STEP / cu([d.shape[2], d.shape[1]])
        return torch.nn.functional.grid_sample(d[:, None], g, padding_mode="border", align_corners=False)[:, 0]

    def cost(self, d):
        e = torch.log1p(((d - self.miss) / .08).pow(2)) * self.w
        return e.sum((1, 2)) / self.w.sum((1, 2)).clamp_min(2000)


def expressions(s, E, base=None):
    """What an expression is told by, for every shot of state s: settings of the brows and of the face (E its saved state), about
    their usual size. base: middle and scale found before."""
    from . import brows
    a = brows.of(s)
    a = np.zeros((s.N, 12)) if a is None else np.concatenate([a["L"], a["R"]], 1)
    # few numbers, as there are few shots: how the brows sit, how unlike they are, and how open the mouth is
    v = np.concatenate([(a[:, :6] + a[:, 6:]) / 2, a[:, :1] - a[:, 6:7], E["jaw"][:, :1] * 10], 1)
    base = base or (np.median(v, 0), np.maximum(v.std(0), 1e-3))
    return cu(((v - base[0]) / base[1]).clip(-3, 3)), base


def line_like(H):
    """0..1 for every place of maps H (k,H,W, >= 0): 1 on lines, 0 on specks, whose surroundings along no direction are like them."""
    r = int(2.5 * LONG / STEP)
    y, x = torch.meshgrid(*[torch.arange(-r, r + 1, device=H.device) * STEP] * 2, indexing="ij")
    t = torch.arange(12, device=H.device)[:, None, None] * np.pi / 12
    K = lambda long: torch.exp(-.5 * ((x * t.cos() + y * t.sin()) / long) ** 2 - .5 * ((y * t.cos() - x * t.sin()) / .5) ** 2).to(H.dtype)
    far, near = K(LONG), K(.5)[:1]
    v = blur(H.clamp_min(0), .4)[:, None]
    f = lambda k: torch.nn.functional.conv2d(v, (k / k.sum((1, 2), keepdim=True))[:, None], padding=r)
    return ((f(far).amax(1) / (f(near)[:, 0] + .004) - .35) / .25).clamp(0, 1)


def frown(brows):
    """The two lines most people get between their brows, as a pattern (H,W, mm), and how much of it goes with brows (N, mm up)."""
    at, top, deep, down = FROWN
    x, y = np.meshgrid(XS, YS)
    off = np.abs(np.abs(x) - at - .06 * (y - 8))
    v = deep * np.exp(-.5 * (off / .5) ** 2) / (1 + np.exp(-(y - 2) / 1.5)) / (1 + np.exp((y - top) / 2))
    return cu(v), (-brows / down).clamp(0, 1.5)


def place_lines(S, h, rest, up=3., side=2.):
    """How far (N,2, mm) the lines of heights h (N,H,W) lie off in every shot as a whole, by trying."""
    best = None
    for u in np.arange(-up, up + .1, .6):
        for v in np.arange(-side, side + .1, 1.):
            off = torch.zeros(len(h), 2, 4, 3, device=h.device)
            off[:, 0], off[:, 1] = float(v), float(u)
            c = 300 * S.sure * S.cost(S.drawn(h, rest, off)) + .25 * (u ** 2 + v ** 2) / SLIP ** 2
            best = (c, off) if best is None else (torch.minimum(c, best[0]), torch.where((c < best[0])[:, None, None, None], off, best[1]))
    return best


def relief(H, fold):
    """Heights in mm that ditches H (k,H,W, how deep) make: none finer than lines are, and none where skin (fold) does not fold."""
    return -blur(H.clamp_min(0), FINE) * fold


def heights(H, a):
    """Skin with patterns H (k,H,W, mm) in amounts a (n,k): (n,H,W) mm. A line gets no deeper than MOST."""
    return -MOST * torch.tanh(torch.einsum("nk,khw->nhw", a, -H) / MOST)


def guess(G, a, sure, usual=0., parts=6):
    """Weights (k,c) that give amounts a (N,k) from what is known of expressions G (N,c) beyond the usual (N,k), and the share of a they
    explain in shots left out, by which is chosen how far they are trusted. Left out are shots next to each other, which are alike."""
    def solve(k, trust):
        g = G[k] * sure[k, None]
        return torch.linalg.solve(g.T @ G[k] + trust * sure[k].sum() * torch.eye(G.shape[1], device=G.device), g.T @ a[k])
    whole, a = a, a - usual
    part, best = torch.arange(len(G), device=G.device) * parts // len(G), None
    spread = (sure[:, None] * (whole - (sure[:, None] * whole).sum(0) / sure.sum()) ** 2).sum().clamp_min(1e-9)
    use = usual if torch.is_tensor(usual) else torch.zeros_like(a)
    for trust in (.03, .1, .3, 1., 3., 10.):
        off = sum((sure[k, None] * ((G[k] @ solve(~k, trust) + use[k]).clamp_min(0) - whole[k]) ** 2).sum()
            for k in (part == j for j in range(parts)) if k.any() and sure[~k].sum() > 0)
        if best is None or off < best[0]:
            best = float(off), trust
    return solve(sure >= 0, best[1]).T, max(0., 1 - best[0] / float(spread))


def learn(S, Z, brow, steps=400):
    """Patterns (k,H,W) in mm, their amounts in every shot of S (N,k), the weights (k,c+1) that guess those from expressions Z (N,c),
    beyond what is usual, and what all shots lack. brow: how far brows are up (N, mm)."""
    N = len(S.miss)
    sure = S.sure * (S.w.sum((1, 2)) > 3000)
    # every pattern starts as the lines of one photo, a dark line as a ditch: the one that shows most of what the others have not
    dark = blur((S.miss * (S.w > 0)).clamp(-.6, .6), .5) * S.fold
    dark, left = (dark + .06).clamp_max(0), sure[:, None, None] * S.w * (S.miss.abs() < .6)
    H, own = [], torch.full((N, MANY), .02, device="cuda")
    rest_of = dark.clone()
    for k in range(MANY):
        i = (rest_of.pow(2) * left).sum((1, 2)).argmax()
        h = rest_of[i].clone()
        share = ((rest_of * h * left).sum((1, 2)) / (h.pow(2) * left).sum((1, 2)).clamp_min(1)).clamp(0, 1.5)
        rest_of = rest_of - share[:, None, None] * h
        own[:, k] = own[:, k] + share
        H.append(-h * 1.5 + .003)
    new = lambda v: v.clone().requires_grad_()
    # what all shots lack alike is no line that comes and goes. It is only told apart here, not drawn: mostly it blurs the skin map
    rest = new(torch.zeros_like(S.fold))
    # the last pattern is what most people have, for a start; the person's own photos then shape it
    H[-1], own[:, -1] = (lambda h, a: (h.to(H[0].dtype), (a * .7).to(own.dtype)))(*frown(brow))
    usual = torch.zeros(N, MANY, device="cuda")
    usual[:, -1] = frown(brow)[1]
    H, own, slip = new(torch.stack(H)), new(own), new(torch.zeros(N, 2, 4, 3, device="cuda"))
    opt = torch.optim.Adam([dict(params=[H], lr=.006), dict(params=[own], lr=.02), dict(params=[rest], lr=.003),
        dict(params=[slip], lr=.02)])
    first = float((S.cost(torch.zeros_like(S.miss)) * sure).sum() / sure.sum())
    for it in range(steps):
        a = own.clamp_min(0)
        if it % 25 == 0:
            with torch.no_grad():                    # specks are no lines
                H.mul_(line_like(H))
        if it in (100, 200):
            with torch.no_grad():                    # small steps do not find lines that lie a few mm off
                slip.copy_(place_lines(S, heights(relief(H, S.fold), a), rest)[1])
        L = relief(H, S.fold)
        d = S.drawn(heights(L, a), rest, slip)
        data = (S.cost(d) * sure).sum() / sure.sum()
        big = a.pow(2).mean(0).sqrt()                # the size of a pattern and of its amounts are one thing: held through both
        loss = 100 * data + 6 * (L.abs().mean((1, 2)) * big).sum() / DEEP + 1. * (slopes(L)[2].pow(2).mean((1, 2)) * big ** 2).sum() \
            + 20 * rest.abs().mean() + .5 * a.mean() + 5 * (L.abs().amax((1, 2)) - 1).clamp_min(0).pow(2).sum() \
            + (slip / SLIP).pow(2).mean() + .02 * (own - usual)[:, -1].pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        H.mul_(line_like(H))
        a, L = own.clamp_min(0), relief(H, S.fold)
        G = torch.cat([Z, torch.ones_like(Z[:, :1])], 1)
        W, held = guess(G, a, sure, usual)
        print(f"creases: misfit of {int((sure > 0).sum())} shots {first:.3f} -> {float(data):.3f}; deepest line "
            f"{float(heights(L, a).amin().abs()):.2f} mm; {100 * held:.0f}% of the amounts follow from the expression in shots left out")
    return L, a, W, rest.detach()


def likely_of(W, Z, brow):
    """Amounts (N,k) that expressions Z (N,c) with brows up by brow (N, mm) make likely."""
    a = torch.cat([Z, torch.ones_like(Z[:, :1])], 1) @ W.T
    a[:, -1] += frown(brow)[1]
    return a.clamp_min(0)


def read(S, H, W, Z, rest, seen, brow, steps=150):
    """How much of patterns H the shots of S show (N,k), from what their expressions Z make likely, or from one of the amounts seen (n,k)
    in other shots where that fits better."""
    G = torch.cat([Z, torch.ones_like(Z[:, :1])], 1)
    likely, N = likely_of(W, Z, brow), len(G)
    sure = S.sure * (S.w.sum((1, 2)) / 20000).clamp(max=1)
    still = torch.zeros(N, 2, 4, 3, device="cuda")
    with torch.no_grad():
        # amounts much alike are tried once
        tried = [likely]
        for v in seen[seen.norm(dim=1).argsort(descending=True)]:
            if all((v - q[0]).norm() > .3 for q in tried[1:]) and len(tried) < 40:
                tried.append(v.expand(N, -1))
        T = [(c * (sure / S.sure.clamp_min(1e-6)) + .3 * (a - likely).pow(2).sum(1), off) for a in tried
            for c, off in [place_lines(S, heights(H, a), rest)]]
        k, here = torch.stack([c for c, _ in T]).argmin(0), torch.arange(N, device="cuda")
        own, start = torch.stack(tried)[k, here] - likely, torch.stack([o for _, o in T])[k, here].clone()
    own = own.requires_grad_()
    slip = start.requires_grad_()
    opt = torch.optim.Adam([dict(params=[own], lr=.04), dict(params=[slip], lr=.03)])
    first = S.cost(S.drawn(heights(H, likely), rest, still)).detach()
    for it in range(steps):
        a = (likely + own).clamp_min(0)
        c = S.cost(S.drawn(heights(H, a), rest, slip))
        # as many pixels as show say how much, and no more
        loss = (300 * sure * c).sum() + .3 * own.pow(2).sum() + (slip / SLIP).pow(2).mean((1, 2, 3)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    m = lambda v: float((v.detach() * S.sure).sum() / S.sure.sum())
    print(f"creases read in {N} shots: misfit {m(first):.3f} as guessed -> {m(c):.3f}, {m(S.cost(torch.zeros_like(S.miss))):.3f} without")
    return a.detach()


def make(sub, fit="face", skin=""):
    """creases.npz: patterns, amounts for both sets of shots, and what guesses them from an expression."""
    from . import brows, groom
    from .paint import Painter
    out, base, usual = {}, None, None
    for tag in ("fit", "held"):
        p = Painter(sub, tag, fit, skin)
        p.creases = None
        h, tex = groom.load(p.s.H)
        p.tex = cu(tex)[None].contiguous()
        S = Shots(p, [(q[0], q[1]) for q in h.parts] if h else [], usual)
        usual = S.usual
        Z, base = expressions(p.s, p.s.mouth(), base)
        b = brows.of(p.s)
        brow = cu(np.zeros(p.s.N) if b is None else (b["L"][:, 0] + b["R"][:, 0]) / 2).to(Z.dtype)
        if tag == "fit":
            H, a, W, rest = learn(S, Z, brow)
            high, seen = S.high, a
        else:
            a = read(S, H, W, Z, rest, seen, brow)
        out["names_" + tag], out["a_" + tag] = p.s.names, a.cpu().numpy()
        out["guess_" + tag] = likely_of(W, Z, brow).cpu().numpy()
        del S
        torch.cuda.empty_cache()
    maps = {k: v.cpu().numpy().astype(np.float32) for k, v in dict(H=H, high=high, W=W).items()}
    np.savez(p.s.H / "creases.npz", mid=base[0], size=base[1], **maps, **out)


def load(s):
    """Patterns on the graphics card and their amounts in the shots of state s, None if not made for these."""
    f = s.H / "creases.npz"
    if not f.exists():
        return None
    z = np.load(f)
    if not np.array_equal(z["names_" + s.tag].astype(str), s.names):
        return None
    return cu(z["H"]), cu(z["a_" + s.tag]), cu(z["high"])


def lay(p, i, box, N, n, on):
    """What the creases of shot i make of the normals n (N,N,3) of the pixels on, and how much darker (log) the bottom of lines is (N,N)."""
    dark = torch.zeros(N, N, device="cuda")
    if p.creases is None:
        return n, dark
    H, a, high = p.creases
    P = p.points(i, box, N, p.s.X)[on]
    v = torch.cat([torch.stack(slopes(heights(H, a[i:i + 1])), 1), high[None, None]], 1)
    x, y, bend, z = torch.nn.functional.grid_sample(v, places(p.s.X, P)[None, None].float(), align_corners=False)[0, :, 0]
    k = ((P[:, 2] - z).abs() < .003).float()         # the face itself, not what lies behind it
    n = n.clone()
    n[on] = tilted(n[on], x * k, y * k).to(n.dtype)
    dark[on] = (HOLLOW * bend * k).to(dark.dtype)
    return n, dark
