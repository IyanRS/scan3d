"""Hair as strands: on the head, eyebrows, moustache and beard. Points spread over the skin learn from all close-ups where hair grows, how
far it stands off and which way it runs; strands are grown along that, in layers, and tied to the skin they grow from. What no photo
shows (usually the back of the head) is carried on from what is around it. The skin map gets plain skin where hair was painted on it.
"""
import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..facefit import normals
from . import fine
from .brows import places
from .common import BALL, EPS, KP_BROW, cu, enc, gl, lin
from .shade import smoother

COUNT = 60000                                        # points on the head, and again on the face alone
BACK = np.array([0, -.6, -1.])                       # hair lies backwards and down where nothing tells root from tip
MOST = 60.                                           # mm: outlines farther off are not this hair
STEPS = 22
# per kind: strands per cm2; how wide each is drawn (mm; on the head it stands for a few hairs); mm over which a border thins out;
# how much it shines against head hair; mm from the border where lines in a photo are the border's own
HEAD = dict(head=True, many=85, width=.11, shine=1., edge=12., own=7., fine=.35, wide=2.)
FACE = dict(head=False, many=500, width=.07, shine=.15, edge=3., own=1.5, fine=.2, wide=.8)
BROW, BEARD = (7., 1.2), (12., 3.)                   # mm: length and height of these hairs, as usual
DARK = .5                                            # log: hair on a face is at least this much darker than its skin
PATCH = .5, 1.                                       # cm2, log: smaller spots, or lighter in their darkest fifth, are stubble or shadow
# single hairs of a brow or beard are drawn darker than the skin map has it there, what is between them lighter
HAIRS, UNDER = .85, 1.06
UNDER_LONG = .5                                      # and between long hairs, against their own colour
THICK = 3.                                           # mm from the hairline: from there on no skin shows through
LIGHTEST = .8                                        # sd: the most a lock is lighter than the usual one
LOCKS = 7., 2.5                                      # mm: how wide locks of hair are, and the finer ones they are made of
COVER = .25, .8                                      # share of hair in a colour from which there is some, and from which it is dense


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


class Spots:
    """Points even over faces (rows of p.fc) of painter p's resting head, which stay on the skin however it moves."""

    def __init__(self, p, rows, n=COUNT, seed=0):
        X, rng = fine.rest(p.s.X), np.random.default_rng(seed)
        F = p.fc.cpu().numpy()[rows]
        a = np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1) / 2
        k = rng.choice(len(F), n, p=a / a.sum())
        self.F, self.b, self.area = F[k], rng.dirichlet([1, 1, 1], n), a.sum() * 1e4 / n       # cm2 each
        self.uv = (p.uv.cpu().numpy()[p.uvf.cpu().numpy()[rows][k]] * self.b[:, :, None]).sum(1)
        self.Q = self.at(X)
        self.n = unit(self.at(normals(torch.tensor(X, device="cuda")[None], p.fc.long())[0].cpu().numpy()))
        self.frames_rest = self.frames(X)
        self.link()

    def link(self):
        self.tree = cKDTree(self.Q)
        self.near = self.tree.query(self.Q, k=13)[1][:, 1:]

    KEEP = ("F", "b", "area", "uv", "Q", "n", "frames_rest")

    @classmethod
    def of(cls, z):
        """Spots from what KEEP names."""
        S = cls.__new__(cls)
        for k in cls.KEEP:
            setattr(S, k, z[k])
        S.link()
        return S

    def at(self, V):
        """Where the points are, or what they have, V given for the drawn points."""
        return (V[self.F] * self.b[:, :, None]).sum(1)

    def frames(self, V):
        """Axes (n,3,3) of each point's piece of skin on head V."""
        a, b, c = (V[self.F[:, k]] for k in range(3))
        z = unit(np.cross(b - a, c - a))
        x = unit(b - a)
        return np.stack([x, np.cross(z, x), z], 2)

    def colours(self, tex, mm=.6):
        """Skin map tex (T,T,3) at the points, blurred a little."""
        T = len(tex)
        g = cv2.GaussianBlur(tex.astype(np.float32), (0, 0), mm * 4 * T / 2048)
        n = len(self.uv) // 200 * 200
        assert n == len(self.uv)
        return cv2.remap(g, (self.uv * T - .5).astype(np.float32).reshape(-1, 200, 2), None, cv2.INTER_LINEAR).reshape(-1, 3)

    def spread(self, v, sure, rounds=300):
        """Values v (n,k), held where sure (n,), smoothed; unseen places start as the nearest sure one."""
        v = np.asarray(v, float).copy()
        ok = sure > 0
        if not ok.any():
            return v
        v[~ok] = v[ok][cKDTree(self.Q[ok]).query(self.Q[~ok])[1]] if (~ok).any() else v[~ok]
        x, v0, w = cu(v), cu(v), cu(sure)[:, None]
        near = torch.tensor(self.near, device="cuda")
        for _ in range(rounds):
            x = (w * v0 + x[near].mean(1)) / (w + 1)
        return x.cpu().numpy()

    def inside(self, m):
        """mm inside the border of the points m, negative outside."""
        d = lambda a, c: cKDTree(self.Q[c]).query(self.Q[a])[0] * 1e3 if a.any() and c.any() else np.full(a.sum(), 99.)
        v = np.zeros(len(m))
        v[m], v[~m] = d(m, ~m), -d(~m, m)
        return v


def lines(im, px, fine=.35, wide=2.):
    """Structure tensor of a picture's brightness: lines about fine mm wide, averaged over wide mm; px pixels per mm."""
    g = np.log(lin(im[..., ::-1] / 255.).mean(2) + .01).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), max(.7, fine * px))
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return [cv2.GaussianBlur(a, (0, 0), max(wide * px, 1.)) for a in (x * x, x * y, y * y)]


def run(J):
    """Direction of the lines in a picture (radians) and how clear they are (0..1), from their structure tensor."""
    return .5 * np.arctan2(2 * J[1], J[0] - J[2]) + np.pi / 2, np.sqrt((J[0] - J[2]) ** 2 + 4 * J[1] ** 2) / (J[0] + J[2] + 1e-6)


def labels(s):
    """Label pictures of a state's shots, and the numbers of hair, bare skin and lips (upper, lower)."""
    from ..sapiens import CLASSES
    z = np.load(s.H / "crop_soft.npz")
    row = {str(n): i for i, n in enumerate(z["names"])}
    of = lambda *c: [CLASSES.index(x) for x in c]
    return z["label"][[row[n] for n in s.names]], *of("Hair"), of("Face_Neck", "Torso"), of("Upper_Lip", "Lower_Lip")


def look(p, S, kind, on=None):
    """What the shots of painter p say about spots S: votes (n,3) for head hair, in all, and for lips, line tensor (n,3,3) on head hair or
    on the spots on (n,), and samples of the hair's outline (m,4): place, mm off the skull."""
    s = p.s
    label, hair_, skin_, lip_ = labels(s)
    n = len(S.Q)
    votes, T, off = np.zeros((n, 3)), np.zeros((n, 3, 3)), []
    for i in range(s.N):
        L, mm = label[i], s.mm("L")[i]
        Y, _, n_ = (v.cpu().numpy() for v in p.finer(i))
        V, nr = S.at(Y), unit(S.at(n_))
        C = V @ s.R[i].T + s.t[i]
        q = s.f[i] * C[:, :2] / C[:, 2:] + s.pp[i]
        nc, ray = nr @ s.R[i].T, unit(C)
        face = -(nc * ray).sum(1)
        P = p.points(i, (0, 0, 512), 512).cpu().numpy()
        k = np.round(q).astype(int)
        ok = (k > 1).all(1) & (k < 510).all(1) & (face > .35)
        k = k.clip(0, 511)
        ok &= np.linalg.norm(P[k[:, 1], k[:, 0]] - V, axis=1) < .004          # nothing of the head in front
        l = L[k[:, 1], k[:, 0]]
        w = face ** 2 * ok
        votes[:, 0] += w * (l == hair_)
        votes[:, 1] += w * np.isin(l, [hair_, *skin_, *lip_])
        votes[:, 2] += w * (l == lip_[1])            # the lower one: hair hangs over the upper
        im, kn = s.native(i)
        if on is None:
            use = cv2.erode((L == hair_).astype(np.uint8), np.ones((9, 9)))[k[:, 1], k[:, 0]] > 0
        else:
            use = on & np.isin(l, skin_) & (kn / mm > 1.2)
        j = np.flatnonzero(ok & use & (face > .5))
        if len(j) > 50:
            u = np.round((q[j] + .5) * kn - .5).astype(int).clip(0, len(im) - 1)
            a, sure = run([m[u[:, 1], u[:, 0]] for m in lines(im, kn / mm, kind["fine"], kind["wide"])])
            # a line in the picture is a plane through the lens; it cuts the skin's own plane
            t = unit(np.cross(np.cross(np.stack([np.cos(a), np.sin(a), 0 * a], 1), ray[j]), nc[j])) @ s.R[i]
            T[j] += (t[:, :, None] * t[:, None]) * (sure ** 2 * face[j] * min(kn / mm, 3))[:, None, None]
        if on is None:
            hair, head = L == hair_, np.linalg.norm(P, axis=2) > 0
            far, (yy, xx) = distance_transform_edt(~head, return_indices=True)
            rim = (cv2.dilate(hair.astype(np.uint8), np.ones((3, 3))) > 0) & (L == 0) & ~head & (far * mm < MOST)
            off.append(np.c_[P[yy[rim], xx[rim]], far[rim] * mm])
    return votes, T, np.concatenate(off) if off else None


def ways(S, T, usual, inside, kind, trust):
    """Root to tip at every spot: photos' lines T where they are clear, told root from tip by what is usual (n,3), and that near borders."""
    flat = lambda v: v - (v * S.n).sum(1, keepdims=True) * S.n
    usual = unit(flat(usual))
    T = T * np.clip((inside - kind["own"]) / kind["own"], 0, 1)[:, None, None]
    w, E = np.linalg.eigh(T[S.tree.query(S.Q, k=25)[1]].mean(1))
    way = E[:, :, 2] * np.sign((E[:, :, 2] * usual).sum(1, keepdims=True) + 1e-9)
    clear = (w[:, 2] - w[:, 1]) / w.sum(1).clip(1e-9) * np.clip(w.sum(1) / .1, 0, 1) * np.abs((way * usual).sum(1)).clip(0, .5) * 2
    way = S.spread(way, .15 * clear + 1e-9, 1500)
    return unit(flat(way) + ((1 - trust) + .6 * np.clip(1 - inside / kind["edge"], 0, 1))[:, None] * usual)


def head_hair(p):
    """The hair of painter p's person on spots over the resting head: dense 0..1, inside mm, high and long mm, way (root to tip)."""
    S = Spots(p, np.flatnonzero(~p.isey.cpu().numpy()))
    votes, T, off = look(p, S, HEAD)
    seen = votes[:, 1] > 1
    # unseen places are like the nearest seen one, but hair ends no lower than it is seen to
    hair = votes[:, 0] / votes[:, 1].clip(1e-6)
    if (seen & (hair > .5)).sum() < 100:
        return S, None
    hair[~seen] = hair[seen][cKDTree(S.Q[seen]).query(S.Q[~seen])[1]]
    hair[~seen & (S.Q[:, 1] < np.quantile(S.Q[seen & (hair > .5), 1], .01))] = 0
    hair = S.spread(hair[:, None], np.where(seen, 5., .1), 60)[:, 0]
    inside = S.inside(hair > .5)
    # thickness: the median outline nearby
    r = cKDTree(off[:, :3]).query(S.Q, k=60, distance_upper_bound=.012)
    ok = np.isfinite(r[0])
    enough = (ok.sum(1) > 15) & (inside > HEAD["own"])
    h = np.where(ok, np.r_[off[:, 3], np.nan][r[1]], np.nan)
    high = np.zeros(len(S.Q))
    high[enough] = np.nanmedian(h[enough], 1)
    high = S.spread(high[:, None], np.where(enough, .03, 0.), 1500)[:, 0] if enough.any() else np.full(len(high), 5.)
    way = ways(S, T, np.tile(unit(BACK), (len(S.Q), 1)), inside, HEAD, .98)
    dense = np.clip((inside + 2.5) / 8, 0, 1) ** 1.5 * (inside > -2.5)       # a hairline thins out
    g = hair > .5
    print(f"hair on {g.mean():.0%} of the head, seen on {seen[g].mean():.0%} of that; {np.median(high[g]):.1f} mm thick")
    # lying hair is about six times as long as it stands high
    long = np.clip(high * 6, 8, 90) * np.clip(.3 + inside / 25, .15, 1)
    return S, dict(dense=dense, inside=inside, high=high, long=long, way=way, seen=seen, kind=HEAD,
        lips=votes[:, 2] / votes[:, 1].clip(1e-6))


def face_hair(p, tex, lips=None):
    """Eyebrows, moustache and beard of painter p's person: where the skin map tex (T,T,3 log) is much darker than the skin about it in
    places where such hair grows. As head_hair, with the colour of hair and of the skin without it (n,3 log). lips: spots and
    share of votes that they are lips."""
    X, F = p.s.X, p.fc.cpu().numpy()
    mid = (X[slice(*BALL["L"])].mean(0) + X[slice(*BALL["R"])].mean(0)) / 2
    m = fine.rest(X)[F].mean(1) - mid
    S = Spots(p, np.flatnonzero(~p.isey.cpu().numpy() & (m[:, 2] > -.075) & (m[:, 1] < .05)))
    q = (S.Q - mid) * 1e3
    x, y = np.abs(q[:, 0]), q[:, 1]
    lip = np.median((X[torch.cat(p.M.lips).cpu().numpy()] - mid)[:, 1]) * 1e3
    brow = (y > 6) & (y < 34) & (x > 3) & (x < 62) & (q[:, 2] > -40)
    beard = (y < lip * .6) & (q[:, 2] > -45)
    c = S.colours(tex)
    v = np.exp(c).mean(1)
    zone, skin = brow | beard, c.copy()
    if lips is not None:
        zone &= lips[1][lips[0].tree.query(S.Q)[1]] < .5
    dark = zone.copy()
    for _ in range(4):                               # skin is what is not dark for its surroundings
        skin = S.spread(c, np.where(dark, 0., .3), 120)
        dark = zone & (c.mean(1) < skin.mean(1) - .25)
        dark = S.inside(dark) > -3
    base = np.exp(skin).mean(1)
    if not (zone & (c.mean(1) < skin.mean(1) - DARK)).sum() > 200:
        return S, None
    k = zone & (c.mean(1) < skin.mean(1) - DARK)
    least = np.quantile(v[k], .1)
    colour = np.median(np.exp(c[k & (v <= np.quantile(v[k], .25))]), 0)
    share = np.clip((base - v) / (base - .9 * least).clip(.01), 0, 1) * zone
    share = S.spread(share[:, None], np.full(len(share), 1.), 6)[:, 0] * zone
    line = (places(p)[[KP_BROW[e] for e in "LR"]] - mid) * 1e3
    for j, a in zip((q[:, 0] > 0, q[:, 0] < 0), line) if np.isfinite(line).all() else ():
        a, j = np.abs(a[np.argsort(np.abs(a[:, 0]))]), j & brow                  # shadow of the socket under a brow is no hair
        share[j] *= np.clip((y[j] - np.interp(x[j], a[:, 0], a[:, 1])) / 1.5 + .7, 0, 1)
    t = np.clip((share - COVER[0]) / (COVER[1] - COVER[0]), 0, 1)
    dense = t * t * (3 - 2 * t)
    k = np.flatnonzero(dense > .3)                   # patches of hair, each of some size
    a, b = np.repeat(np.arange(len(S.Q)), S.near.shape[1]), S.near.reshape(-1)
    ok = (dense[a] > .3) & (dense[b] > .3)
    part = connected_components(coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), (len(S.Q),) * 2), directed=False)[1]
    big = np.bincount(part[k], minlength=part.max() + 1) * S.area > PATCH[0]
    for v in np.flatnonzero(big):
        big[v] = np.quantile((skin - c).mean(1)[k[part[k] == v]], .8) > PATCH[1]
    if not big.any():
        return S, None
    keep = np.zeros(len(dense), bool)
    keep[k] = big[part[k]]
    near = cKDTree(S.Q[keep]).query(S.Q)[0]
    dense *= near < .003
    share *= np.clip((.012 - near) / .004, 0, 1)     # stubble stays what it is, colour of the skin
    inside = S.inside(dense > .3)
    _, T, _ = look(p, S, FACE, on=dense > .3)
    side = np.sign(q[:, 0])
    out = np.clip(x / 18, 0, 1.6)
    usual = np.stack([side * np.where(brow, 1., out), np.where(brow, np.clip(1.1 - x / 28, -.35, 1), -1.), np.zeros(len(x))], 1)
    way = ways(S, T, usual, inside, FACE, .5)
    L, H = (np.where(brow, BROW[k], BEARD[k]) for k in (0, 1))
    print(f"hair on the face: brows {dense[brow].sum() * S.area:.1f} cm2, moustache and beard {dense[beard].sum() * S.area:.1f} cm2")
    return S, dict(dense=dense, inside=inside, high=H, long=L, way=way, kind=FACE, skin=skin, share=share, colour=colour, map=c)


def bare(p, tex, parts):
    """Skin map tex (T,T,3 log) with plain skin where hair of the parts [(S, g)] was painted on it."""
    T = len(tex)
    v = p.uv * 2 - 1
    v = torch.cat([v, torch.zeros_like(v[:, :1]), torch.ones_like(v[:, :1])], 1)[None].contiguous()
    r, _ = dr.rasterize(gl(), v, p.uvf, (T, T))
    # the corners of the map have places of their own, so each face gets its corners written out
    X = cu(fine.rest(p.s.X))[p.fc.long()].reshape(-1, 3)
    P, _ = dr.interpolate(X[None].contiguous(), r, torch.arange(len(X), device="cuda", dtype=torch.int32).reshape(-1, 3))
    on = (r[0, ..., 3] > 0) & ~p.isey[(r[0, ..., 3] - 1).long().clamp_min(0)]
    y, x = (a.cpu().numpy() for a in torch.nonzero(on, as_tuple=True))
    P, tex = P[0][on].cpu().numpy(), tex.copy()
    for S, g in parts:
        if g is None:
            continue
        if "skin" in g:
            to, w = g["skin"], np.clip((g["share"] - .12) / .2, 0, 1)
            w = S.spread(np.maximum(w, np.clip((g["inside"] + 5) / 3, 0, 1))[:, None], np.ones(len(w)), 4)[:, 0]
        else:                                        # near a hairline the map has some of the hair in it
            c = S.colours(tex)
            to = S.spread(c, np.where(g["inside"] < -14, .3, 0.), 600)
            w = np.clip((g["inside"] + 7) / 4, 0, 1)
        d, j = S.tree.query(P, k=4, distance_upper_bound=.006, workers=4)
        ok = np.isfinite(d[:, 0])
        d, j = d[ok], np.where(np.isfinite(d[ok]), j[ok], j[ok][:, :1])
        e = np.where(np.isfinite(d), 1 / (d + 3e-4), 0)
        e /= e.sum(1, keepdims=True)
        w, to = (w[j] * e).sum(1)[:, None], (to[j] * e[..., None]).sum(1)
        if "skin" not in g:                          # and farther out where it is darker than the skin
            far = np.clip(((g["inside"][j] * e).sum(1) + 13) / 5, 0, 1)
            w = np.maximum(w[:, 0], far * np.clip((to - tex[y[ok], x[ok]]).mean(1) / .06, 0, 1))[:, None]
        tex[y[ok], x[ok]] = tex[y[ok], x[ok]] * (1 - w) + to * w
    return tex


def locks(root, seed=2):
    """How much lighter each strand is by the lock it lies in (sd 1), from the strands' roots (n,3): a lock is lit as one, and dark where
    it ends. That is what one sees of hair from afar; single hairs are too fine."""
    rng, out = np.random.default_rng(seed), np.zeros(len(root))
    tree = cKDTree(root)
    for mm in LOCKS:
        # as many as fit side by side: strands within reach of a strand tell how dense they are
        many = np.median(tree.query_ball_point(root[:: max(len(root) // 500, 1)], mm * 1e-3, return_length=True)) / np.pi
        at = rng.choice(len(root), max(int(len(root) / max(many, 1)), 1), replace=False)
        d, of = cKDTree(root[at]).query(root)
        d = (d / (mm * 1e-3)).clip(0, 1.2)
        v = .7 * rng.normal(size=len(at))[of] - 1.6 * d ** 2
        out += (v - v.mean()) / (v.std() + 1e-9)
    # no lock is far lighter than the rest: a few white streaks would read as grey hair
    out = np.minimum(out / (out.std() + 1e-9), LIGHTEST)
    return (out - out.mean()) / (out.std() + 1e-9)


def grow(S, g, loose=1., seed=0):
    """Strands from what head_hair or face_hair found. Gives places (n,STEPS+1,3) on the resting head, how deep each point lies in the
    hair (0 at the skin, 1 outside) and the spot it is nearest to. loose: how much tufts wave and stray."""
    rng = np.random.default_rng(seed)
    Q, n, kind = S.Q, S.n, g["kind"]
    count = int(g["dense"].sum() * S.area * kind["many"])
    if count < 20:
        return None
    small = not kind["head"]
    many = g["dense"] * np.clip(g["share"], 0, 1) if small else g["dense"]
    count = int(count * many.sum() / g["dense"].sum())
    root = rng.choice(len(Q), count, p=many / many.sum())
    x = Q[root] + unit(np.cross(n[root], rng.normal(size=(count, 3)))) * rng.uniform(0, .0005 if small else .0012, (count, 1))
    # tufts: neighbours lean the same way and meet towards their tips
    tufts = rng.choice(count, max(count // (12 if small else 45), 1), replace=False)
    of = cKDTree(x[tufts]).query(x)[1]
    lean = rng.normal(0, .10, len(tufts))[of] + rng.normal(0, .07, count)
    # and wave: each with its own length of wave
    loose = loose * np.clip(g["long"][root] / 45, .1, 1)                      # short hair has no room to wave
    size, turn = rng.normal(0, .42, len(tufts))[of] * loose, rng.uniform(0, 2 * np.pi, len(tufts))[of]
    wave = rng.uniform(18, 40, len(tufts))[of] * 1e-3
    puff = np.exp(rng.normal(0, .22, len(tufts))[of] * loose)
    layer = rng.uniform(0, 1, count) ** .7
    taper = lambda i: np.clip((g["inside"][i] + 1) / kind["edge"], .08, 1)
    length = g["long"][root] * rng.uniform(.75, 1.1, count) * 1e-3
    if small:                                        # what is dark is hair, tips and all: none goes on past it
        y, go, at = x.copy(), np.zeros(count), np.ones(count, bool)
        for _ in range(STEPS):
            i = S.tree.query(y)[1]
            at &= g["inside"][i] > -.5
            go += at / STEPS
            y = y + g["way"][i] * (length / STEPS)[:, None]
        length = np.clip(length * go, 2.5e-3, None)
    out, deep, place = [], [], []
    for k in range(STEPS + 1):
        t = k / STEPS
        d, i = S.tree.query(x, k=6)
        w = 1 / (d + 5e-4)
        w /= w.sum(1, keepdims=True)
        mean = lambda v: (v[i] * w[..., None]).sum(1)
        c, m = mean(Q), unit(mean(n))
        x = x - ((x - c) * m).sum(1, keepdims=True) * m
        up = np.minimum(t / .35, 1)
        up = up * (2 - up) * layer * (1 - .15 * t)
        out.append(x + m * ((mean(g["high"][:, None])[:, 0] * taper(i[:, 0]) * up * puff + .1) * 1e-3)[:, None])
        deep.append(up)
        place.append(i[:, 0])
        v = mean(g["way"])
        v = unit(v - (v * m).sum(1, keepdims=True) * m)
        a = lean * (1 + loose) / 2 + size * np.sin(2 * np.pi * t * length / wave + turn)
        x = x + unit(v + np.cross(m, v) * a[:, None]) * (length / STEPS)[:, None]
    P = np.stack(out, 1)
    pull = (np.linspace(0, 1, STEPS + 1) ** 1.5 * (.3 if small else .55))[None, :, None]
    mate = P[tufts][of]
    P = P + (mate - P) * pull * (np.linalg.norm(mate[:, :1] - P[:, :1], axis=2, keepdims=True) < .012)
    place = np.stack(place, 1)
    if small:                                        # short hair goes with the skin at its root, not with what it lies on
        place[:] = root[:, None]
    return P.astype(np.float32), np.stack(deep, 1).astype(np.float32), place


class Hair:
    """Strands of several parts [(S, g, strands, colour (3,))] that can be drawn on a painter's shots. shine: strength of the highlight
    against the hair's own colour."""
    SHARP = 24.                                      # how narrow the highlight is
    TILT = .1                                        # radians: scales of a hair turn it towards the root

    def __init__(self, parts, shine=1.):
        self.parts, self.shine = [tuple(q) for q in parts if q[2] is not None], float(shine)
        k = STEPS + 1
        self.n = sum(len(q[2][0]) for q in self.parts)
        deep, place, colour, self.off = [], [], [], []
        for S, g, (p, d, j), c in self.parts:
            j = j.reshape(-1)
            self.off.append(np.einsum("nij,ni->nj", S.frames_rest[j], p.reshape(-1, 3) - S.Q[j]))
            deep.append(d.reshape(-1))
            place.append(j)
            colour.append(np.tile(c, (len(j), 1)))
        self.place, self.tint = place, 1.
        to = lambda v: torch.tensor(v, device="cuda").long()
        self.gpu = [(to(q[0].F), cu(q[0].b)[:, :, None], to(j), cu(o)) for q, j, o in zip(self.parts, place, self.off)]
        first = np.cumsum([0] + [len(q[0].Q) for q in self.parts])
        self.at = torch.tensor(np.concatenate([j + b for j, b in zip(place, first)]), device="cuda")
        self.deep, self.colour = cu(np.concatenate(deep))[:, None], cu(np.concatenate(colour))
        self.each = cu(np.random.default_rng(1).normal(-.04, .28, self.n))[:, None].expand(self.n, k).reshape(-1, 1)
        self.locks, self.clump = cu(np.concatenate([locks(q[2][0][:, 0]) if q[1]["kind"]["head"] else np.zeros(len(q[2][0]))
            for q in self.parts]))[:, None].expand(self.n, k).reshape(-1, 1), 0.
        self.gain = 1.
        self.thick = cu(np.concatenate([(q[1]["inside"][j] / THICK).clip(0, 1) if q[1]["kind"]["head"] else np.zeros(len(j))
            for q, j in zip(self.parts, place)]))[:, None]
        a = (torch.arange(self.n, device="cuda")[:, None] * k + torch.arange(k - 1, device="cuda")).reshape(-1) * 2
        rows = lambda v: torch.cat([torch.full((len(q[2][0]) * k,), float(v(q[1]["kind"])), device="cuda") for q in self.parts])
        self.width, self.fur, self.gloss = (rows(v)[:, None] for v in (lambda d: d["width"], lambda d: not d["head"], lambda d: d["shine"]))
        self.toned()
        self.F = torch.stack([torch.stack([a, a + 1, a + 2], 1), torch.stack([a + 1, a + 3, a + 2], 1)], 1).reshape(-1, 3).int()

    def posed(self, p, i):
        """Strand points (m,3) on the head of shot i, and the spots under them with their normals."""
        V, _, n = p.finer(i)
        P, Q, N = [], [], []
        for (S, *_), (F, b, j, o) in zip(self.parts, self.gpu):
            q = (V[F] * b).sum(1)
            x = torch.nn.functional.normalize(V[F[:, 1]] - V[F[:, 0]], dim=1)
            z = torch.nn.functional.normalize(torch.linalg.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), dim=1)
            P.append(q[j] + torch.einsum("nij,nj->ni", torch.stack([x, torch.linalg.cross(z, x), z], 2)[j], o))
            Q.append(q)
            N.append(torch.nn.functional.normalize((n[F] * b).sum(1), dim=1))
        return torch.cat(P), torch.cat(Q), torch.cat(N)

    def answers(self, p, i, block, on, P, Q, n, pick=None):
        """How strongly strand points (all, or pick) answer light from directions on: pieces of (soft (m,K), highlight (m,K))."""
        t = P.view(self.n, STEPS + 1, 3)
        t = torch.nn.functional.normalize(torch.cat([t[:, 1:] - t[:, :-1], t[:, -1:] - t[:, -2:-1]], 1), dim=2).reshape(-1, 3)
        # light reaches hair as it reaches the skin under it
        R = torch.cat([block.reach(a, b, on) for a, b in zip(Q.split(60000), n.split(60000))])
        eye = cu(-p.s.R[i].T @ p.s.t[i])
        ids = torch.arange(len(P), device="cuda") if pick is None else pick
        for j in ids.split(150000):
            td = t[j] @ block.D[on].T
            v = torch.nn.functional.normalize(eye - P[j], dim=1)
            tv = (t[j] * v).sum(1, keepdim=True)
            fur = self.fur[j] > 0                    # short hair lies in the open, lit much as the skin is
            shade = torch.where(fur, 1., .3 + .7 * self.deep[j])
            # soft light round the hair, and the cone of a mirror's reflection, turned a little
            c = torch.cos(torch.asin(td.clamp(-.999, .999)) + torch.asin(tv.clamp(-.999, .999)) + 2 * self.TILT).clamp_min(0)
            r = R[self.at[j]] * shade
            side = (1 - td ** 2).clamp_min(0).sqrt()
            yield r * torch.where(fur, .8 + .25 * side, side), r * shade * c ** self.SHARP

    def lit(self, p, i, sun, P, Q, n):
        """Colour of every strand point in the light of a shot."""
        block, x = sun
        on = torch.nonzero(x.amax(1) > 1e-3 * x.max())[:, 0]
        c, g = self.colour, self.colour.mean(1, keepdim=True) * self.shine * self.tint * self.gloss
        got = [(a @ x[on], b @ x[on]) for a, b in self.answers(p, i, block, on, P, Q, n)]
        return (torch.cat([a for a, _ in got]) * c + torch.cat([b for _, b in got]) * g * self.glossy) * self.own

    def cast(self, p, i, box, N, P):
        """Strands P and the head drawn at N pixels: the rasterizer's answer, faces, how many points are the head's, and how much of the
        pixels it is drawn on each strand point really covers: all of them where hair lies in many layers."""
        s = p.s
        C = P @ cu(s.R[i]).T + cu(s.t[i])
        z = C[:, 2]
        to = lambda C: (float(s.f[i]) * C[:, :2] / C[:, 2:] + cu(s.pp[i]) + .5 - cu(box[:2])) / box[2] * 2 - 1
        u, k = to(C), STEPS + 1
        w = u.view(self.n, k, 2)
        d = torch.cat([w[:, 1:] - w[:, :-1], w[:, -1:] - w[:, -2:-1]], 1).reshape(-1, 2)
        d = torch.nn.functional.normalize(torch.stack([-d[:, 1], d[:, 0]], 1), dim=1)
        thin = (1 - .6 * torch.linspace(0, 1, k, device="cuda") ** 2).repeat(self.n)[:, None]
        true = self.width * 1e-3 * float(s.f[i]) / z[:, None] / box[2] * thin
        half = true.clamp_min(1. / N)                # at least a pixel wide
        u = torch.stack([u - d * half, u + d * half], 1).reshape(-1, 2)
        H = p.finer(i)[1]
        U, Z = torch.cat([to(H), u]), torch.cat([H[:, 2], z.repeat_interleave(2)])
        dz = (Z - Z.min()) / (Z.max() - Z.min()) * 1.6 - .8
        F = torch.cat([p.fc, self.F + len(H)]).contiguous()
        r, _ = dr.rasterize(gl(), torch.stack([U[:, 0] * Z, U[:, 1] * Z, dz * Z, Z], 1)[None].contiguous(), F, (N, N))
        return r, F, len(H), true / half * (1 - self.thick) + self.thick

    def seen(self, p, i, sun, im=None, size=160):
        """The hair's pixels in a shot at size pixels: strand point in front (m,), what the photo has there (m,3), answers to every
        direction (soft, highlight), which part each belongs to, and how the skin answers (k,K)."""
        s = p.s
        im = s.native(i)[0] if im is None else im
        if getattr(self, "_of", None) is not s:
            self._of, self._label = s, labels(s)
        label, hair_, skin_, _ = self._label
        P, Q, n = self.posed(p, i)
        r, *_ = self.cast(p, i, (0, 0, 512), size, P)
        small = lambda m: torch.tensor(cv2.erode(cv2.resize(m.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST),
            np.ones((3, 3))) > 0, device="cuda")
        y = cu(lin(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)[..., ::-1] / 255.))
        k = r[0, ..., 3] > len(p.fc)
        _, nr, on, ey = p.layers(i, (0, 0, 512), size)
        ok = on & ~ey & ~k & small(p.mask[i])
        v = torch.zeros_like(r[0, ..., 3], dtype=torch.long)
        v[k] = self.F[(r[0, ..., 3][k] - 1).long() - len(p.fc)][:, 0].long() // 2
        part = torch.cat([torch.full((o.shape[0],), a, device="cuda") for a, o in enumerate(self.off)])
        head = torch.tensor([q[1]["kind"]["head"] for q in self.parts], device="cuda")[part[v]]
        k &= torch.where(head, small(label[i] == hair_), small(np.isin(label[i], skin_)))
        v, y = v[k], y[k]
        got = list(self.answers(p, i, sun[0], slice(None), P, Q, n, v))
        skin = sun[0].reach(p.points(i, (0, 0, 512), size)[ok], nr[ok])
        return v, y, torch.cat([a for a, _ in got]), torch.cat([b for _, b in got]), part[v], skin

    def lamps(self, x, got, rounds=6, steps=60, calm=6., small=.02):
        """Light x (K,3) of a shot, found on its skin, with the lamps added that only its hair shows: above and behind. What would light
        the skin as well would have been seen there, so it is dear (calm)."""
        v, y, soft, high, part, skin = got
        k = torch.tensor([q[1]["kind"]["head"] for q in self.parts], device="cuda")[part]
        if k.sum() < 60:
            return x
        c = self.colour[v][k].mean(1, keepdim=True)
        A = (soft[k] + self.shine * high[k]).float()
        y = (y[k] / self.colour[v][k]).float()
        x = x.float()
        base, face = A @ x, (skin.float() @ x).mean(1, keepdim=True).clamp_min(.02)
        L = smoother(self.sphere)
        d = torch.zeros_like(x)
        B = skin.float() / face
        fixed = calm * B.T @ B / len(B)
        for _ in range(rounds):
            p = (base + A @ d).clamp_min(2e-3)
            e = (p.log() - y.clamp_min(2e-3).log()).pow(2).mean(1).sqrt()
            w = (1 / (1 + (e / .8) ** 2))[:, None] / p.mean(1, keepdim=True).clamp_min(.03) ** 2 / len(A)
            G = (A * w).T @ A
            G = G + fixed + torch.diagonal(G).mean() * (small * torch.eye(len(G), device=G.device) + .02 * L.T @ L)
            b = (A * w).T @ (y - base)
            s = 1 / G.abs().sum(1).max()
            z, t = d, 1.
            for _ in range(steps):
                d1 = (z - s * (G @ z - b)).clamp_min(0)
                t1 = (1 + (1 + 4 * t * t) ** .5) / 2
                z, d, t = d1 + (t - 1) / t1 * (d1 - d), d1, t1
        return x + d

    def light(self, p, i, sun, im=None):
        """The light of a shot for its hair."""
        self.sphere = sun[0].D
        return sun[0], self.lamps(sun[1], self.seen(p, i, sun, im))

    def match(self, p, shots):
        """Finds the hair's colours and its shine on the photos of these shots."""
        S = []
        for i in shots:
            im = p.s.native(i)[0]
            sun = p.sun(i, im)
            self.sphere = sun[0].D
            S.append((sun[1].float(), [a if a.dtype == torch.long else a.float() for a in self.seen(p, i, sun, im)]))
        # Light only ever comes on top of what the skin shows, so the colour is that of the shots where the hair is darkest. On a face
        # skin shows between hairs; what the skin map has where they are densest is their colour (a hair turns part of its side away)
        head = [q[1]["kind"]["head"] for q in self.parts]
        is_head = torch.tensor(head, device="cuda")
        found, ratio = [], []
        for a in range(len(self.parts)):
            if not head[a]:
                found.append((self.parts[a][1]["colour"] / .8).clip(2e-3, .8))
                continue
            C = []
            for x, (v, y, soft, high, q, _) in S:
                k = q == a
                if k.sum() < 40:
                    continue
                e = y[k] / (soft[k] @ x).clamp_min(1e-2)
                C.append(e.median(0)[0].cpu().numpy())
                ratio.append(((soft[k] @ x).median() / (high[k] @ x).median().clamp_min(1e-6)).item())
            C = np.array(C) if C else np.full((1, 3), .02)
            C = C[np.argsort(C.mean(1))][:max(len(C) * 6 // 10, 1)]
            found.append(np.median(C, 0).clip(2e-3, .8))
        ratio = np.median(ratio) if ratio else 1.
        # Some places are lighter than others in every photo, whatever the light: combed flat, thin with skin showing through, bleached.
        # And dark hair is mostly shine; how much of its brightness is, is what then leaves the photos the least unexplained
        S = [(x, g) for x, g in S if is_head[g[4]].sum() >= 100]
        best = []
        for own in (.8, .45, .2) if S else (1.,):
            self.paint([c * own for c in found], (1 - own) / own * ratio)
            tone = self.learn_tone(S, is_head)
            self.toned(tone)
            best.append((np.median([m[0] for m in self.misses(S, is_head)]) if S else 0, own, tone))
        own, tone = min(best, key=lambda b: b[0])[1:]
        self.paint([c * own for c in found], (1 - own) / own * ratio)
        self.toned(tone)
        print("hair colour " + "; ".join(str(np.round(c, 4)) for c in found) + f", {own:.0%} of it its own, the rest shine (unexplained, "
            f"log: {' '.join(f'{b[1]:g}:{b[0]:.3f}' for b in best)})")

    def shown(self, x, got, k):
        """Log brightness of the hair's pixels k as drawn in light x."""
        v, _, soft, high, _, _ = got
        c = self.colour[v][k]
        d = (soft[k] @ x) * c + (high[k] @ x) * c.mean(1, keepdim=True) * self.shine * self.tint
        return (d * self.own[v][k]).mean(1).clamp_min(1e-4).log()

    def misses(self, S, is_head):
        """Per shot of S, on head hair: spread of photo against drawing, likeness of their patterns, contrast against the photo's (log)."""
        up = lambda v: (torch.quantile(v, .92) - torch.quantile(v, .5)).item()
        out = []
        for x, got in S:
            k = is_head[got[4]]
            d, z = self.shown(self.lamps(x, got), got, k), got[1][k].mean(1).clamp_min(1e-3).log()
            e = z - d
            like = torch.corrcoef(torch.stack([d, z]))[0, 1].item()
            out.append(((e - e.median()).abs().mean().item(), like, up(d) - up(z), e.median().item()))
        return out

    def learn_tone(self, S, is_head):
        """How much lighter (log) each spot of the head is than hair as a rule, from its misses in all shots of S."""
        a = next((a for a, q in enumerate(self.parts) if q[1]["kind"]["head"]), None)
        if a is None or not S:
            return None
        spots, g = self.parts[a][:2]
        first = sum(len(q[0].Q) for q in self.parts[:a])
        E = []
        self.toned()
        for x, got in S:
            k = is_head[got[4]]
            e = got[1][k].mean(1).clamp_min(1e-3).log() - self.shown(self.lamps(x, got), got, k)
            E.append((self.at[got[0]][k].cpu().numpy() - first, e.cpu().numpy()))
        tone = np.zeros(len(spots.Q))
        for _ in range(3):
            up, n = np.zeros(len(tone)), np.zeros(len(tone))
            for j, e in E:
                e = (e - np.median(e - tone[j])).clip(-2, 2)
                np.add.at(up, j, e / len(j))
                np.add.at(n, j, 1 / len(j))
            tone = spots.spread((up / n.clip(1e-12))[:, None], n / (3 * np.median(n[n > 0])), 40)[:, 0]
        # at the border it is the skin beside it that is lighter
        inner = np.clip((g["inside"] - 5) / 6, 0, 1)
        return ((tone - np.median(tone[inner > .9])).clip(-1.3, 1.3) if (inner > .9).any() else 0 * tone) * inner

    def toned(self, tone=None):
        self.tone = tone
        lock = lambda f: (lambda v: v / v.mean())((f * self.clump * self.locks).exp())
        self.own = self.each.exp() * lock(1.) * torch.where(self.fur > 0, 1., self.gain)
        self.glossy = lock(2.)                       # shine shows locks more than colour does
        for a, (q, j) in enumerate(zip(self.parts, self.place)):
            if tone is not None and q[1]["kind"]["head"]:
                at = sum(len(o) for o in self.off[:a])
                self.own[at:at + len(j)] *= cu(np.exp(tone[j]))[:, None]

    def paint(self, colours, shine):
        """Sets the colour (3,) of each part and the shine."""
        self.shine = float(shine)
        # light is known up to its tint only (what the skin map leaves over), so a highlight is as tinted as the hair looks
        c = np.asarray(colours[0], float)
        self.tint = cu(c / c.mean())
        self.parts = [(*q[:3], np.asarray(c, float)) for q, c in zip(self.parts, colours)]
        # hair on a face is seen best in the skin map, spot by spot
        self.colour = cu(np.concatenate([np.exp(q[1]["map"])[j] * HAIRS if "map" in q[1] else np.tile(q[3], (len(j), 1))
            for q, j in zip(self.parts, self.place)]))

    def draw(self, p, i, box, size, x, sun, ss=3):
        """Hair over a finished drawing x (BGR picture from Painter.draw), or alone on black without one."""
        N = size * ss
        P, Q, n = self.posed(p, i)
        r, F, h, cover = self.cast(p, i, box, N, P)
        c = torch.cat([torch.zeros(h, 4, device="cuda"), torch.cat([self.lit(p, i, sun, P, Q, n).float(), cover.float()],
            1).repeat_interleave(2, 0)])
        o, _ = dr.interpolate(c[None].contiguous(), r, F)
        on = (r[0, ..., 3:] > len(p.fc)).float() * o[0, ..., 3:]
        y = torch.nn.functional.avg_pool2d(torch.cat([o[0, ..., :3] * on, on], 2).permute(2, 0, 1)[None], ss)[0].permute(1, 2, 0)
        alone = x is None
        base = torch.zeros_like(y[..., :3]) if alone else cu(lin(x[..., ::-1] / 255.)).clone()
        # the skin between the roots lies in their shade
        X = p.points(i, box, size, V=p.s.X)
        q = X.abs().sum(2) > 0
        for S, g, _, c in [] if alone else self.parts:
            if not g["kind"]["head"]:                # hairs too fine to be seen one by one, as dense as the skin map had them
                d, j = S.tree.query(X[q].cpu().numpy(), k=6, distance_upper_bound=.004, workers=4)
                e = np.where(np.isfinite(d), 1 / (d.clip(max=1) + 3e-4), 0)
                j, e = j.clip(max=len(S.Q) - 1), e / e.sum(1, keepdims=True).clip(1e-9)
                w = ((np.clip((g["share"] - .12) / .2, 0, 1) * (g["dense"] > .02))[j] * e).sum(1)
                c_ = (np.exp(g["map"])[j] * e[..., None]).sum(1) * UNDER if "map" in g else np.tile(c, (len(w), 1))
                at = np.flatnonzero(w > .01)
                k = torch.nonzero(q)[torch.tensor(at, device="cuda")]
                Y, m = p.points(i, box, size)[k[:, 0], k[:, 1]], p.layers(i, box, size)[1][k[:, 0], k[:, 1]]
                w = cu(w[at])[:, None]
                base[k[:, 0], k[:, 1]] = base[k[:, 0], k[:, 1]] * (1 - w) + sun[0].shade(Y, m, sun[1]).exp() * cu(c_[at]) * w
                continue
            d, j = S.tree.query(X[q].cpu().numpy(), distance_upper_bound=.004, workers=4)
            j = j.clip(max=len(S.Q) - 1)
            w = np.clip((g["inside"][j] + 1) / 9, 0, 1)
            w = cu(w * w * (3 - 2 * w) * np.isfinite(d))[:, None]
            Y, _, m = (v.cpu().numpy() for v in p.finer(i))
            under = sun[0].shade(cu(S.at(Y)[j]), cu(unit(S.at(m))[j]), sun[1]).exp() * cu(c) * UNDER_LONG
            base[q] = base[q] * (1 - w) + under * w
        y = base * (1 - y[..., 3:]) + y[..., :3]
        return (enc(y.clamp(0, 1).cpu().numpy()) * 255).clip(0, 255).astype(np.uint8)[..., ::-1].copy()


def waves(p, h, shots, suns, size=768):
    """How much hair waves about its own direction, in photos and as drawn: lines about 1 mm wide against the run of the 8 mm around."""
    out = []
    label, hair_, *_ = labels(p.s)
    for i in shots:
        im, kn = p.s.native(i)
        mm = p.s.mm("L")[i]
        px = size / 512 / mm
        q = cv2.resize((label[i] == hair_).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
        q = cv2.erode(q, np.ones((int(8 * px) | 1,) * 2)) > 0
        if kn / mm < 1.2 or q.sum() < 2000:
            continue
        y = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        d = h.draw(p, i, (0, 0, 512), size, None, suns[i], ss=1)
        row = []
        for v in (y, d):
            (a, w), (b, _) = run(lines(v, px, .5, 1.)), run(lines(v, px, .5, 8.))
            row.append((np.sin(a - b)[q] ** 2 * w[q]).sum() / w[q].sum())
        out.append(row)
    return np.array(out).reshape(-1, 2)


def patterns(p, h, i, light, size=640):
    """Head hair of shot i drawn against its photo: how much lighter (log), and how strong its pattern finer than 2 mm and that of 2 to
    10 mm is (1 = as in the photo); None if too little shows."""
    label, hair_, *_ = labels(p.s)
    im, kn = p.s.native(i)
    mm = p.s.mm("L")[i]
    px = size / 512 / mm
    d = h.draw(p, i, (0, 0, 512), size, None, light, ss=2)
    m = cv2.resize((label[i] == hair_).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    m = cv2.erode(m & (d.max(2) > 0).astype(np.uint8), np.ones((int(4 * px) | 1,) * 2)) > 0
    if m.sum() < 1500:
        return None
    blur = lambda v, r: cv2.GaussianBlur(v, (0, 0), max(r, .1))
    photo = np.log(lin(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA) / 255.) + EPS).mean(2).astype(np.float32)
    # the drawing as blurred as the photo is
    drawn = np.log(blur(lin(d / 255.).astype(np.float32), .6 * max(size / 512 / kn, 1)) + EPS).mean(2)
    f = lambda v: ((v - blur(v, px))[m].std(), (blur(v, px) - blur(v, 5 * px))[m].std())
    return np.r_[np.median(drawn[m]) - np.median(photo[m]), np.array(f(drawn)) / np.maximum(f(photo), 1e-3)]


def settle(p, h, suns):
    """How much locks of hair stand out, and how light it is, so that finished drawings look like the photos of shots suns."""
    lights, found = {i: h.light(p, i, x) for i, x in suns.items()}, []
    for h.clump in (0., .3, .6, .9):
        h.toned(h.tone)
        r = [q for q in (patterns(p, h, i, x) for i, x in lights.items()) if q is not None]
        if len(r) < 2:
            h.clump = .6                             # nothing tells: as most hair has it
            h.toned(h.tone)
            return
        found.append((h.clump, *np.median(r, 0)))
    f = np.array(found)
    miss = np.log(f[:, 2:]).mean(1)                  # rises with the strength
    h.clump = float(np.interp(0, np.maximum.accumulate(miss), f[:, 0]))
    # half of what is missing: shots differ by as much as that, and hair too light looks grey
    h.gain = float(np.exp(-.5 * np.interp(h.clump, f[:, 0], f[:, 1])).clip(.6, 1.6))
    h.toned(h.tone)
    print(f"locks of hair stand out by {h.clump:.2f}, {h.gain:.2f} times as light as single photos of it had it; patterns fine and coarse, "
        "drawn against photos: " + "; ".join(f"{a:g}: {b:.2f} {c:.2f}" for a, _, b, c in found))


def make(sub, fit="face", skin="", shots=36):
    """Finds the hair of a person and writes it to groom.npz, with the skin map without hair."""
    from .paint import Painter
    p = Painter(sub, "fit", fit, skin)
    tex = p.tex[0].cpu().numpy()
    S, g = head_hair(p)
    parts = [(S, g), face_hair(p, tex, (S, g["lips"]) if g else None)]
    tex = bare(p, tex, parts)
    parts = [q for q in parts if q[1]]
    if not parts:
        print("no hair found")
        (p.s.H / "groom.npz").unlink(missing_ok=True)
        return
    best = []
    sharp = np.argsort([-p.s.native(i)[1] / p.s.mm("L")[i] for i in range(p.s.N)])[:8]
    suns = {i: p.sun(i) for i in sharp}
    for loose in (.3, .8, 1.4) if parts[0][1]["kind"]["head"] else (.6,):
        h = Hair([(*q, grow(*q, loose=loose if q[1]["kind"]["head"] else .4), np.full(3, .02)) for q in parts])
        w = waves(p, h, sharp, suns) if parts[0][1]["kind"]["head"] else []
        best.append((abs(np.median(w[:, 1] - w[:, 0])) if len(w) else abs(loose - .8), loose, h, np.median(w, 0) if len(w) else None))
    # noise makes lines waver too; where no drawing comes near the photos they do not tell, and the least is taken
    told = len(best) < 2 or any(b[3] is not None and b[3][1] >= .85 * b[3][0] for b in best)
    _, loose, h, _ = min(best, key=lambda b: b[0]) if told else best[0]
    print(f"tufts wave {loose:g} (photos, drawn: " + "; ".join(f"{b[1]:g}: {b[3][0]:.3f} {b[3][1]:.3f}" for b in best
        if b[3] is not None) + ")")
    h.match(p, range(0, p.s.N, max(1, p.s.N // shots)))
    if h.parts[0][1]["kind"]["head"]:
        settle(p, h, suns)
    out = dict(n=len(h.parts), clump=h.clump, gain=h.gain, shine=h.shine, tint=h.tint.cpu().numpy(), log=tex.astype(np.float16),
        loose=loose)
    for a, (S, g, (P, d, j), c) in enumerate(h.parts):
        out.update({f"{a}_{k}": getattr(S, k) for k in S.KEEP}, **{f"{a}_g_{k}": v for k, v in g.items() if k != "kind"})
        out.update({f"{a}_head": g["kind"]["head"], f"{a}_P": P, f"{a}_deep": d, f"{a}_place": j, f"{a}_colour": c})
    if h.tone is not None:
        out["tone"] = h.tone
    np.savez_compressed(p.s.H / "groom.npz", **out)


def load(H):
    """Hair and the skin map without it (T,T,3 log) from groom.npz in folder H."""
    z = dict(np.load(H / "groom.npz"))
    parts = []
    for a in range(int(z["n"])):
        g = {k.split("_g_")[1]: v for k, v in z.items() if k.startswith(f"{a}_g_")}
        g["kind"] = HEAD if z[f"{a}_head"] else FACE
        S = Spots.of({k: z[f"{a}_{k}"] for k in Spots.KEEP})
        parts.append((S, g, tuple(z[f"{a}_{k}"] for k in ("P", "deep", "place")), z[f"{a}_colour"]))
    h = Hair(parts)
    h.paint([q[3] for q in parts], z["shine"])
    h.tint = cu(z["tint"])
    h.clump, h.gain = float(z.get("clump", 0)), float(z.get("gain", 1))
    h.toned(z.get("tone"))
    return h, z["log"].astype(np.float32)


def hair_score(sub, fit="face", skin="", size=512):
    """Compares the hair with unseen photos."""
    from .paint import Painter
    p = Painter(sub, "held", fit, skin)
    if not (p.s.H / "groom.npz").exists():
        return None
    h, _ = load(p.s.H)
    label, hair_, skin_, _ = labels(p.s)
    is_head = torch.tensor([q[1]["kind"]["head"] for q in h.parts], device="cuda")
    R = []
    for i in range(p.s.N):
        im, kn = p.s.native(i)
        L, mm = label[i], p.s.mm("L")[i]
        there = cv2.resize((im.max(2) > 0).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
        there = cv2.erode(cv2.morphologyEx(there, cv2.MORPH_CLOSE, np.ones((15, 15))), np.ones((5, 5))) > 0
        m = (L == hair_) & there
        if m.sum() < 800:
            continue
        sun = p.sun(i, im)
        h.sphere = sun[0].D
        P, *_ = h.posed(p, i)
        r, *_ = h.cast(p, i, (0, 0, 512), size, P)
        f = ((r[0, ..., 3] - 1).long() - len(p.fc)).clamp_min(0)
        part = torch.cat([torch.full((len(o),), a, device="cuda") for a, o in enumerate(h.off)])
        on = ((r[0, ..., 3] > len(p.fc)) & is_head[part[h.F[f][..., 0].long() // 2]]).cpu().numpy()
        ok = ((L == 0) | m | np.isin(L, skin_)) & there
        got = h.seen(p, i, sun, im)
        x = [a if a.dtype == torch.long else a.float() for a in got]
        light = sun[0], h.lamps(sun[1], x)
        d = h.draw(p, i, (0, 0, 512), size, None, light, ss=2)
        y = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        (a, u), (b, v) = (run(lines(k, 1 / mm)) for k in (y, d))
        q = cv2.erode((m & on).astype(np.uint8), np.ones((int(8 / mm) | 1,) * 2)) > 0
        w = (u * v)[q] ** 2
        turn = np.degrees(np.abs((a - b + np.pi / 2) % np.pi - np.pi / 2))[q]
        z = h.misses([(sun[1].float(), x)], is_head)[0] if is_head[x[4]].sum() > 100 else (np.nan,) * 4
        R.append([(on & ok & m).sum() / ((on & ok) | m).sum(), (turn * w).sum() / w.sum() if q.sum() > 300 else np.nan, *z])
    if not R:
        return None
    R = np.array(R)
    o = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan for c in R.T])
    print(f"hair in {len(R)} unseen photos: outline overlap {o[0]:.2f}, strands off by {o[1]:.0f} deg (chance 45), "
        f"brightness {-o[5]:+.2f} log, likeness of its pattern {o[3]:.2f}, contrast {np.exp(o[4]):.2f} of the photo's")
    return R
