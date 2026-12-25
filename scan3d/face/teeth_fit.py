"""Shape, gaps and turn of every tooth, from all close-ups at once: the drawn teeth are moved until their light and dark, and
above all the dark lines between them, fall where the photos have them."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch

from ..facefit import expm
from . import mouth_parts as mp
from . import teeth_shape as ts
from .common import LOOP, State, T32, T64, gl, lin, number
from .lips import labels

N, MM = 256, 54.0                                    # size of the close-ups, pixels and mm
PX = N / MM


def smooth(x, sg):
    """x (n,c,h,w), sg px"""
    if sg < .25:
        return x
    n = int(3 * sg) + 1
    g = torch.exp(-torch.arange(-n, n + 1, device="cuda").float() ** 2 / 2 / sg ** 2)
    g = g / g.sum()
    b, c, h, w = x.shape
    y = torch.nn.functional.conv2d(x.reshape(b * c, 1, h, w), g[None, None, None], padding=(0, n))
    return torch.nn.functional.conv2d(y, g[None, None, :, None], padding=(n, 0)).reshape(b, c, h, w)


def turn(a):
    """(n,3) degrees about x,y,z together"""
    a = a * np.pi / 180
    t = (a.square().sum(1) + 1e-12).sqrt()[:, None, None]
    O = 0 * a[:, 0]
    K = torch.stack([O, -a[:, 2], a[:, 1], a[:, 2], O, -a[:, 0], -a[:, 1], a[:, 0], O], 1).reshape(-1, 3, 3)
    return torch.eye(3, device="cuda") + t.sin() / t * K + (1 - t.cos()) / t ** 2 * K @ K


class Views:
    """Upright close-ups of the teeth at full detail, and where the teeth may be compared (never on the lips)."""
    def __init__(self, sub, tag):
        st = State(sub, tag)
        E = st.mouth()
        LAB, _ = labels(st)
        z = np.load(st.H / "mouthfit.npz")
        tn = z["turn_" + tag]
        mm = st.mm("L")
        tilt = np.linalg.norm(st.R[:, :2, 1], axis=1)
        gx, gy = np.meshgrid(np.arange(N), np.arange(N))
        num = [number(n) for n in st.names]

        def one(i):
            L = LAB[i]
            t = np.isin(L, (26, 27))
            if not E["lips_ok"][i] or t.sum() * mm[i] ** 2 < 18:
                return None
            n = st.R[i][:2, 1] / tilt[i]
            a = np.array([-n[1], n[0]])
            a = a * np.sign(a @ st.R[i][:2, 0])
            y, x = np.nonzero(t)
            c = np.array([x.mean(), y.mean()])
            k = 1 / PX / mm[i]
            p = c + a * ((gx - N / 2 + .5) * k)[..., None] - n * ((gy - N / 2 + .5) * k)[..., None]
            im, f = st.native(i)
            q = ((p + .5) * f - .5).astype(np.float32)
            sm = cv2.GaussianBlur(im, (0, 0), .45 * k * f) if k * f > .8 else im
            ph = cv2.remap(sm, q[..., 0], q[..., 1], cv2.INTER_CUBIC)
            W = lambda M: cv2.GaussianBlur(cv2.remap(M.astype(np.float32), p[..., 0].astype(np.float32),
                p[..., 1].astype(np.float32), cv2.INTER_LINEAR), (0, 0), 1.5) > .5
            el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r * PX) + 1,) * 2)
            teeth = W(t)
            lips = W(np.isin(L, (24, 25)))
            tong = W(L == 28)
            near = cv2.dilate(teeth.astype(np.uint8), el(2.2)) > 0
            m = near & ~(cv2.dilate(lips.astype(np.uint8), el(.45)) > 0) & ~tong & ((p >= 0) & (p < 511)).all(2)
            inside = W(np.isin(L, (24, 25, 26, 27, 28)) | ~np.isin(L,
                np.unique(L[cv2.dilate(t.astype(np.uint8), np.ones((9, 9))) > 0])))
            hull = np.zeros((N, N), np.uint8)
            pt = np.argwhere(teeth | lips | tong)[:, ::-1]
            cv2.fillConvexPoly(hull, cv2.convexHull(pt.astype(np.int32)), 1)
            m &= hull > 0
            dU, dL = (cv2.distanceTransform((~W(L == v)).astype(np.uint8), cv2.DIST_L2, 5) if W(L == v).any()
                else np.full((N, N), 1e4, np.float32) for v in (27, 26))
            return (i, np.r_[c, a, n, k], ph, m, f / mm[i], dU <= dL) if m.sum() / PX ** 2 > 12 else None
        with ThreadPoolExecutor(6) as ex:
            r = [x for x in ex.map(one, range(st.N)) if x]
        self.st = st
        self.ids = np.array([x[0] for x in r])
        if not r:
            self.ids = np.zeros(0, int)
            return
        self.fr = [num[i] for i in self.ids]
        A = T32(np.array([x[1] for x in r]))
        self.c, self.a, self.n, self.k = A[:, :2], A[:, 2:4], A[:, 4:6], A[:, 6]
        self.im = np.array([x[2] for x in r])
        self.m = T32(np.array([x[3] for x in r]))
        self.q = np.array([x[4] for x in r])
        self.up = T32(np.array([x[5] for x in r]))
        self.lum = T32(lin(self.im.astype(float) / 255) @ [.1, .6, .3]).clamp_min(1e-4).sqrt()
        i = self.ids
        self.R, self.t, self.f, self.pp = (T32(x[i]) for x in (st.R, st.t, st.f, st.pp))
        j = E["jaw"][i].copy()
        j[:, 0] += np.radians(tn[i, 0])
        self.Rj = expm(T64(j)).float()
        self.J, self.slide = T32(E["J"]), T32(E["slide"][i])
        self.x0 = torch.zeros((len(i), 12), device="cuda")
        self.x0[:, 1] = T32(tn[i, 1])
        self.x0[:, 3] = T32(tn[i, 2])
        self.gl = gl()
        self.N = N
        f, nt, ng = ts.faces()
        F = np.concatenate([f, f + nt + ng])
        self.F = torch.tensor(F, dtype=torch.int32, device="cuda").contiguous()
        self.nt, self.ng = nt, ng
        self.area = self.m.sum((1, 2)) / PX ** 2
        self.lipz = float(st.X[LOOP][:, 2].max()) + .008

    def subset(self, k):
        o = object.__new__(Views)
        o.__dict__.update(self.__dict__)
        k = np.asarray(k)
        kt = torch.tensor(k, device="cuda")
        [setattr(o, n, getattr(self, n)[kt]) for n in ("c", "a", "n", "k", "m", "up", "lum", "R", "t", "f", "pp",
            "Rj", "slide", "x0", "area")]
        o.ids, o.im, o.q = self.ids[k], self.im[k], self.q[k]
        o.fr = [self.fr[j] for j in k]
        return o

    def row(self, up):
        """Only the pixels nearer one row's teeth, and only the shots that show that row."""
        m = self.m * (self.up if up else 1 - self.up)
        k = torch.nonzero(m.sum((1, 2)) / PX ** 2 > 14)[:, 0].cpu().numpy()
        o = self.subset(k)
        o.m = m[torch.tensor(k, device="cuda")]
        o.area = o.m.sum((1, 2)) / PX ** 2
        return o, k

    def night(self):
        """Pixels inside the mouth that are plainly dark in the photo: no tooth may be drawn there."""
        if getattr(self, "_night", None) is None or self._night.shape != self.lum.shape:
            L = self.lum ** 2
            hi = torch.stack([torch.quantile(l[m > .5], .85) if (m > .5).any() else l.max() for l, m in zip(L,
                self.m)])
            self._night = ((smooth(L[:, None], .2 * PX * self.N / 256)[:, 0] < .16 * hi[:, None, None])
                & (self.m > .5)).float()
        return self._night

    def half(self):
        o = object.__new__(Views)
        o.__dict__.update(self.__dict__)
        o.N = self.N // 2
        pl = torch.nn.functional.avg_pool2d
        o.lum = pl(self.lum[:, None], 2)[:, 0]
        o.m = (pl(self.m[:, None], 2)[:, 0] > .99).float()
        return o

    def posed(self, UL, x):
        """x (n,12): upper shift mm and turn deg, lower shift mm and turn deg, on top of head and jaw."""
        U, L = UL
        pu = U[:self.nt].mean(0).detach()
        pl = L[:self.nt].mean(0).detach()
        rot = turn
        self.Tu = rot(x[:, 3:6])
        self.Tl = self.Rj @ rot(x[:, 9:12])
        u = torch.einsum("nij,vj->nvi", self.Tu, U - pu) + pu + x[:, None, :3] * 1e-3
        l = torch.einsum("nij,vj->nvi", rot(x[:, 9:12]), L - pl) + pl + x[:, None, 6:9] * 1e-3
        l = torch.einsum("nij,nvj->nvi", self.Rj, l - self.J) + self.J + self.slide[:, None]
        return torch.cat([u, l], 1)

    def draw(self, UL, ac, x, sh):
        """Channels: upper teeth, lower teeth (shaded), gums, empty."""
        P = self.posed(UL, x)
        Cm = torch.einsum("nij,nvj->nvi", self.R, P) + self.t[:, None]
        z = Cm[..., 2]
        q = self.f[:, None, None] * Cm[..., :2] / z[..., None] + self.pp[:, None] - self.c[:, None]
        uv = torch.stack([(q * self.a[:, None]).sum(2), -(q * self.n[:, None]).sum(2)],
            2) / self.k[:, None, None] / N * 2
        z0, z1 = z.amin(1, keepdim=True).detach(), z.amax(1, keepdim=True).detach()
        clip = torch.stack([uv[..., 0] * z, uv[..., 1] * z, ((z - z0) / (z1 - z0) * 1.6 - .8) * z, z], 2).contiguous()
        F = self.F.long()
        V0 = torch.cat(UL)
        fn = torch.linalg.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]]) * 1e6
        vn = torch.zeros_like(V0)
        for j in range(3):
            vn = vn.index_add(0, F[:, j], fn)
        vn = torch.nn.functional.normalize(vn, dim=1, eps=1e-9)
        nu = self.nt + self.ng
        vn = torch.cat([torch.einsum("nij,vj->nvi", self.Tu, vn[:nu]), torch.einsum("nij,vj->nvi", self.Tl, vn[nu:])],
            1)
        cam = torch.nn.functional.normalize(torch.einsum("nji,nvj->nvi", self.R, Cm), dim=2)
        face = (vn * cam).sum(2).abs()
        V = torch.cat(UL)
        a = torch.cat(ac)
        b = (sh[0] + (1 - sh[0]) * face) * (1 - sh[1] * a.clamp(-1, 1) ** 6) * torch.exp(
            -(self.lipz - V[:, 2]).clamp_min(0) * 1e3 / 30)
        n1 = self.nt + self.ng
        e = torch.zeros(3, 2 * n1, device="cuda")
        e[0, :self.nt] = 1
        e[1, n1:n1 + self.nt] = 1
        e[2, self.nt:n1] = 1
        e[2, n1 + self.nt:] = 1
        at = torch.cat([(b[:, :, None] * e.T[None]), torch.ones_like(b)[..., None]], 2)
        r, _ = dr.rasterize(self.gl, clip, self.F, (self.N, self.N))
        o, _ = dr.interpolate(at.contiguous(), r, self.F)
        o = torch.where(r[..., 3:] > 0, o, torch.zeros_like(o))
        o = dr.antialias(o.contiguous(), r, clip, self.F)
        self.rast = r
        o = o.permute(0, 3, 1, 2)
        return torch.cat([o[:, :3], 1 - o[:, 3:]], 1)

    def like(self, o, sg, lum=None, full=False):
        """Best lighting for the drawing, solved per shot; gives the miss as a share of the photo's own contrast, per pixel."""
        N = self.N
        o = smooth(o, sg)
        y = smooth((self.lum if lum is None else lum)[:, None], sg)[:, 0]
        g = (torch.arange(N, device="cuda") + .5) / N * 2 - 1
        X, Y = g[None, None].expand(len(y), N, N), g[None, :, None].expand(len(y), N, N)
        U, L, G, D = o.unbind(1)
        T = U + L
        B = torch.stack([U, L, T * X, T * Y, T * X * X, T * X * Y, T * Y * Y, G, D, D * X, D * Y], 1)
        m = self.m[:, None]
        A = (B * m).flatten(2)
        H = A @ A.transpose(1, 2) / m.sum((2, 3)).clamp_min(1)[..., None]
        v = (A @ (y * self.m).flatten(1)[..., None]) / m.sum((2, 3)).clamp_min(1)[..., None]
        reg = torch.diag(T32([1, 1, 30, 30, 30, 30, 30, 1, 1, 30, 30])) * 1e-4
        c = torch.linalg.solve(H + reg, v)
        p = (B * c[..., None]).sum(1)
        mu = (y * self.m).sum((1, 2)) / self.m.sum((1, 2))
        sd = (((y - mu[:, None, None]) ** 2 * self.m).sum((1, 2)) / self.m.sum((1, 2))).sqrt().clamp_min(.01)
        q = y - p
        r = q / sd[:, None, None] * self.m
        if full:
            return r, p
        sb = 1.6 * PX * N / 256
        dm = smooth(m, sb).clamp_min(.05)
        hp = lambda z: ((z[:, None] - smooth(z[:, None] * m, sb) / dm)[:, 0]) * self.m
        hy = hp(y)
        sh_ = (hy.square().sum((1, 2)) / self.m.sum((1, 2))).sqrt().clamp_min(.012)
        return r, hp(q) / sh_[:, None, None]


GL = 25.
SX = T32([1.0, 1.2, 1.0, 4, 4, 3, 1.0, 1.2, 1.0, 4, 4, 3])             # usual shift (mm) and turn (deg) of each row between shots
SX_LOW = T32([1.0, 1.2, 1.0, 4, 4, 3, 1.0, 2.4, 1.0, 6, 5, 5])         # the same with a jaw that is less well known


def fit(v, p, d, g, x, sh, stages, shape=True, lum=None, log=None, hold=None, detail=None, dark=0.,
        slack=SX):
    """One gradient descent over both rows, all shots. p, d, g as teeth_shape.build, x (n,12) each shot's own shift and turn of
    the rows, sh how teeth darken when seen aslant. stages: (steps, blur px, are the teeth free). Each shot's pose always is.
    hold: index or mask of p, d, g kept as given; dark: price of a tooth drawn over plainly dark mouth; slack: how far x may go."""
    p0 = T32(mp.START)
    p0[[0, 1, 2, 3, 4, 7, 8, 9]] = T32(p)[[0, 1, 2, 3, 4, 7, 8, 9]]
    pl = T32(mp.LOOSE) * T32([3., 1, .5, .5, 1, 1, 1, .5, .5, 1, 1, 1])
    dl = T32(ts.LOOSE)
    dz = torch.zeros((28, 11), device="cuda")
    dz[:14, 6] = T32(d)[:14, 6].mean()
    dz[14:, 6] = T32(d)[14:, 6].mean()
    dz[14:, 2] = T32(d)[14:, 2].mean()
    u = [((T32(p) - p0) / pl), (T32(d) - dz) / dl, T32(g) / GL, (T32(x) - 0) / slack, T32(sh).clone()]
    u = [a.detach().clone().requires_grad_(True) for a in u]
    w = (v.area.sqrt() * T32(np.clip(v.q, .8, 3.5)))
    w = w * (1. if detail is None else T32(detail))
    w = w / w.sum()
    opt = torch.optim.Adam([dict(params=u[:3], lr=.03), dict(params=u[3:4], lr=.03), dict(params=u[4:], lr=.01)],
        betas=(.9, .99))
    mir = torch.tensor(list(range(13, -1, -1)) + list(range(27, 13, -1)), device="cuda")
    k = 0
    v2 = v.half()
    lum2 = None if lum is None else torch.nn.functional.avg_pool2d(lum[:, None], 2)[:, 0]
    for steps, sg, free in stages:
        for it in range(steps):
            f_ = min(1, (it + 5) / 25) * (.5 + .5 * np.cos(np.pi * it / steps) * .8 + .1)
            opt.param_groups[0]["lr"] = .035 * f_ if (shape and free) else 0.
            opt.param_groups[1]["lr"] = .04 * f_
            opt.param_groups[2]["lr"] = .01 * f_ if shape else 0.
            UL, ac = ts.build(p0 + u[0] * pl, dz + u[1] * dl, u[2] * GL)
            vv = v if sg < 1.5 else v2
            o_ = vv.draw(UL, ac, u[3] * slack, u[4].clamp(.02, .9))
            r, hr = vv.like(o_, sg if vv is v else sg / 2, lum if vv is v else lum2)
            n_ = vv.m.sum((1, 2)).clamp_min(1)
            e = .4 * (r ** 2 / (1 + r ** 2 / 1.5)).sum((1, 2)) / n_ + .6 * (hr ** 2 / (1 + hr ** 2 / 3)).sum((1,
                2)) / n_
            e = e + (dark * ((o_[:, 0] + o_[:, 1]) * vv.night()).sum((1, 2)) / vv.night().sum((1, 2)).clamp_min(30)
                if dark else 0)
            prior = .0008 * (u[0] ** 2).sum() + .0002 * ((u[1] ** 2).sum()
                + .7 * ((u[1] - u[1][mir]) ** 2).sum()) + .001 * (u[2] ** 2).sum() + .01 * (w[:, None]
                * u[3] ** 2).sum()
            loss = (w * e).sum() + prior
            opt.zero_grad()
            loss.backward()
            [torch.nan_to_num_(a.grad, 0, 0, 0) for a in u if a.grad is not None]
            hold and [u[0].grad.__setitem__(hold[0], 0), u[1].grad.__setitem__(hold[1], 0), u[2].grad.__setitem__(
                hold[2], 0)]
            opt.step()
            k += 1
        if log:
            log(f"  blur {sg / PX:.2f} mm, {'teeth free' if free and shape else 'pose only'}: left over "
                f"{(w * e).sum().item():.3f} of the contrast, prior {prior.item():.3f}")
    with torch.no_grad():
        return (p0 + u[0] * pl).cpu().numpy(), (dz + u[1] * dl).cpu().numpy(), (u[2] * GL).cpu().numpy(), (u[3]
            * slack).detach().cpu().numpy(), u[4].detach().cpu().numpy(), e.detach().cpu().numpy(), float((w * e).sum()
            + prior)


def score(v, p, d, g, x, sh, sg=1.2):
    with torch.no_grad():
        UL, ac = ts.build(T32(p), T32(d), T32(g))
        r, pr = v.like(v.draw(UL, ac, T32(x), T32(sh)), sg, None, True)
        _, hr = v.like(v.draw(UL, ac, T32(x), T32(sh)), sg)
        n_ = v.m.sum((1, 2))
        return 1 - ((r ** 2).sum((1, 2)) / n_).cpu().numpy(), pr.cpu().numpy(), 1 - ((hr ** 2).sum((1, 2))
            / n_).cpu().numpy()


def sheet(v, p, d, g, x, sh, out, order=None, n=16, other=None):
    """Photo; drawn teeth lit to match, inside the compared area; photo with the drawn outlines."""
    c, pr, _ = score(v, p, d, g, x, sh, .3)
    w = v.rast[..., 3].long().cpu().numpy() - 1
    f, nt, ng = ts.faces()
    nf = len(f)
    per = (len(f) - len(mp.tri_rings(85, 14, 0))) // 14
    tooth = np.where((w >= 0) & (w % nf < per * 14), (w % nf) // per + 14 * (w // nf), -1)
    m = v.m.cpu().numpy() > 0
    O = np.argsort(-v.q * v.area.sqrt().cpu().numpy()) if order is None else order
    T = []
    c2 = score(v, *other, .3)[:2] if other else None
    for j in O[:n]:
        im = v.im[j]
        lum = np.clip(pr[j], 0, 1) ** 2
        gr = lambda l: np.repeat((255 * np.where(l <= .0031308, 12.92 * l, 1.055 * np.maximum(l, 1e-6) ** (1 / 2.4)
            - .055))[..., None], 3, 2)
        dim = im * .25
        a = im.copy()
        cv2.putText(a, f"{v.fr[j]} {c[j]:.2f}", (5, 16), 0, .5, (80, 255, 255), 1, cv2.LINE_AA)
        b = np.where(m[j][..., None], gr(lum), dim).astype(np.uint8)
        e = (tooth[j] != np.roll(tooth[j], 1, 0)) | (tooth[j] != np.roll(tooth[j], 1, 1))
        l = im.copy()
        l[e & m[j]] = (60, 255, 60)
        col = [a]
        if other:
            col.append(np.where(m[j][..., None], gr(np.clip(c2[1][j], 0, 1) ** 2), dim).astype(np.uint8))
        T.append(np.vstack(col + [b, l]))
    k = 8
    T += [np.zeros_like(T[0])] * (-len(T) % k)
    cv2.imwrite(out, np.vstack([np.hstack(T[i:i + k]) for i in range(0, len(T), k)]), [1, 92])


def many(v, p, say=print, lum=None, only=None):
    """Upper row: starts read off the photos laid flat along the arch. Lower row: average teeth of the size just found, from
    several positions. Then everything in full."""
    from . import teeth_arch as ta
    P, D, G, X = np.array(p, float), np.zeros((28, 11)), np.zeros(2), np.zeros((len(v.ids), 12))
    A = []
    b, k = v.row(True)
    lb = None if lum is None else lum[torch.tensor(k, device="cuda")]
    if lb is not None:
        b = b.subset(np.arange(len(k)))
        b.lum = lb
    U = ta.Unroll(b, True, P)
    C = ta.search(U, say)
    C += [c for c in ta.near(U, (3., 5., 7.)) if all(abs(c[3] - q[3]) > .5 for q in C)]
    for c in C:
        q, d, g, x, _ = ta.start(U, c, P, True, say)
        A.append((fit(b, q, d, g, x, SH, [(20, 3.5, False), (35, 2.5, True), (35, 1.6, True)]), c[1:]))
    A.sort(key=lambda a: a[0][6])
    say("  upper row, cost by start (half-width, depth, forward):", [(round(a[0][6], 4), a[1]) for a in A])
    r = A[0][0]
    if only:
        return A, k
    P[:7] = r[0][:7]
    D[:14] = r[1][:14]
    G[0] = r[2][0]
    X[k, :6] = r[3][:, :6]
    return lower(v, P, D, G, X, r[4], p[7], say, lum)


def lower(v, P, D, G, X, S, y, say=print, lum=None):
    """The lower row by itself, from several sizes and positions, then both rows in full."""
    b, k = v.row(False)
    if len(k) < FEW:                                 # hardly ever seen: average teeth, as large as the upper ones are
        say(f"  lower row shows in only {len(k)} shots: average ones")
        P, D, X = P.copy(), D.copy(), X.copy()
        P[7:] = y, *mp.START[8:]
        P[9] = 1.05 / P[0]
        D[14:], X[:, 6:] = 0, 0
        return fit(v, P, D, G, X, S, [(30, 1.6, False)], False, lum=lum, log=say)
    lb = None if lum is None else lum[torch.tensor(k, device="cuda")]
    A = []
    for size in (.85, 1.0):
        for z in (0, 4):
            # the row half a tooth to the side, so that it can lock on either way
            for ph in (0, .5):
                q, d, g = P.copy(), D.copy(), G.copy()
                q[8] = z
                q[9] = 1.05 / P[0]
                q[7] = y
                d[14:] = 0
                d[14:, 6] = np.log(size / P[0])
                d[14:, 2] = 1 - 9 * (1 - size / P[0]) * .5
                d[21, 0] = ph * 5.4 * size / P[0]
                d[20, 0] = -d[21, 0]
                A.append((fit(b, q, d, g, 0 * X[k], S, [(15, 3.5, False), (35, 2.5, True), (35, 1.6, True)], lum=lb),
                    (size, z, ph)))
    A.sort(key=lambda a: a[0][6])
    say("  lower row, cost by start (size, forward, sideways):", [(round(a[0][6], 4), a[1]) for a in A])
    r = A[0][0]
    P, D, G, X = P.copy(), D.copy(), G.copy(), X.copy()
    m = r[0][0] / P[0]
    P[7:] = r[0][7:]
    P[9] *= m
    D[14:] = r[1][14:]
    D[14:, 6] += np.log(m)
    G[1] = r[2][1]
    X[k, 6:] = r[3][:, 6:]
    return fit(v, P, D, G, X, S, [(20, 2.5, False), (50, 1.6, True), (110, .8, True)], lum=lum, log=say)


FEW = 3                                              # shots with teeth needed to say anything about them
SH = [.35, .3]
POSE = [(50, 5., False), (40, 2.5, False)]
ONLY = POSE + [(40, 1.4, False), (30, .8, False)]


def covered(v, p, d, g, x, sh):
    """Percent of the plainly dark mouth that is drawn as teeth, per shot."""
    with torch.no_grad():
        o = v.draw(*ts.build(T32(p), T32(d), T32(g)), T32(x), T32(sh))
        n = v.night()
        ok = n.sum((1, 2)) > 60
        return (100 * (((o[:, 0] + o[:, 1]) > .1) * n).sum((1, 2))[ok] / n.sum((1, 2))[ok]).cpu().numpy()


def pose_shots(v, p, d, g, sh, starts):
    """Each shot's own shift of the rows, from several starts and once more with the lower row 3 mm higher; the best counts."""
    up = starts[0].copy()
    up[:, 7] += 3
    R = [fit(v, p, d, g, x, sh, [(14, 1.8, False)], False, slack=SX_LOW) for x in [*starts, up]]
    best = np.argmin([r[5] for r in R], 0)
    return np.array([R[c][3][i] for i, c in enumerate(best)])


def hold_edges(d, size, edges):
    """Puts the lower front teeth between known edges: 7 numbers, mm along the arch, right canine .. left canine."""
    W, d = mp.LO[:, 0], d.copy()
    d[14:, 0] = .3 / size
    for t, w in zip(range(18, 24), np.diff(edges)):
        d[t, 6] = np.log((w - .3) / size / W[[2, 1, 0, 0, 1, 2][t - 18]])
    d[21, 0], d[20, 0] = (.3 + edges[3]) / size, (.3 - edges[3]) / size
    return d


def fit_teeth(sub, lower_edges=None, out="teethfit.npz"):
    """teethfit.npz. lower_edges: where the edges of the lower front teeth are, if someone read them off the photos; without
    them the lower row can lock on a whole tooth to the side."""
    v, te = Views(sub, "fit"), Views(sub, "held")
    p1 = np.load(v.st.H / "mouthfit.npz")["p1"]
    none = (np.zeros((28, 11)), np.zeros(2))
    print(f"{len(v.ids)} shots, {len(te.ids)} unseen")
    empty = dict(x_held=np.zeros((0, 12)), gx_held=np.zeros((0, 12)), ids_held=te.ids)
    if len(v.ids) < FEW or len(v.row(True)[1]) < FEW:
        print("teeth show too seldom: average ones instead")
        np.savez(v.st.H / out, p=p1, d=none[0], g=none[1], sh=SH, x_fit=np.zeros((1, 12)), ids_fit=np.zeros(0, int), p1=p1,
            **{**empty, "ids_held": np.zeros(0, int)})
        return
    p, d, g, x, sh = many(v, p1)[:5]
    every, upper = slice(None), torch.zeros((28, 11), dtype=torch.bool, device="cuda")
    upper[:14] = True
    if lower_edges is not None:
        d = hold_edges(d, p[0], np.asarray(lower_edges, float))
        keep = upper.clone()
        keep[14:, [0, 6]] = True
        x = pose_shots(v, p, d, g, sh, [x])
        p, d, g, x, sh = fit(v, p, d, g, x, sh, [(30, 1.4, True), (50, .8, True)], hold=(slice(0, 7), keep, slice(0, 1)), slack=SX_LOW)[:5]
    # heights and the tilt of each row once more, with no tooth allowed over plainly dark mouth; widths and turns stay
    kp, kd = torch.ones(12, dtype=torch.bool, device="cuda"), torch.ones((28, 11), dtype=torch.bool, device="cuda")
    kp[[6, 11]] = False
    kd[:, [2, 5]] = False
    kd[:14, [1, 3, 4, 10]] = False
    kd[[3, 4, 5, 8, 9, 10], 0] = False
    kd[[3, 4, 5, 8, 9, 10], 6] = False
    p, d, g, x, sh = fit(v, p, d, g, x, sh, [(30, 1.4, True), (60, .8, True)], hold=(kp, kd, slice(0, 2)), dark=.6, slack=SX_LOW)[:5]
    if not len(te.ids):
        np.savez(v.st.H / out, p=p, d=d, g=g, sh=sh, x_fit=x, ids_fit=v.ids, p1=p1, **empty)
        return
    x0 = te.x0.cpu().numpy()
    last = [(25, 1.4, False), (25, .8, False)]
    xh = fit(te, p, d, g, pose_shots(te, p, d, g, sh, [x0]), sh, last, False, slack=SX_LOW)[3]
    xa = fit(te, p1, *none, pose_shots(te, p1, *none, SH, [x0]), SH, last, False, slack=SX_LOW)[3]
    for up in (True, False):
        w, k = te.row(up)
        if not len(k):
            continue
        a, b = score(w, p1, *none, xa[k], SH), score(w, p, d, g, xh[k], sh)
        print(f"  unseen, {'upper' if up else 'lower'} row, {len(k)} shots: explained, average teeth {np.median(a[0]):.2f}, "
            f"their own {np.median(b[0]):.2f}; gaps and edges {np.median(a[2]):.2f}, {np.median(b[2]):.2f}")
    print(f"  dark mouth wrongly covered by teeth, unseen: {covered(te, p1, *none, xa, SH).mean():.0f}% -> "
        f"{covered(te, p, d, g, xh, sh).mean():.0f}%")
    np.savez(v.st.H / out, p=p, d=d, g=g, sh=sh, x_fit=x, x_held=xh, ids_fit=v.ids, ids_held=te.ids, gx_held=xa, p1=p1)
    sheet(te, p, d, g, xh, sh, str(v.st.H / out.replace(".npz", "_held.jpg")), other=(p1, *none, xa, SH))
