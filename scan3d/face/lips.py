"""Opens and closes each shot's mouth until the drawn lip edges run where the lip labels end: both edges that face each other, and where the
lower lip ends below, as lips get thin when a mouth is torn open."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch

from ..facefit import Model, expm, normals
from .common import EPS, F0, LOOP, MP, State, T64, gl, lin


CHIN = .15                                           # what the jaw's skin, as first found, counts beside the rest of the face's
POUT = 2.                                            # mm that lips usually come forward: one photo hardly shows it, and must not hide it
LOW = .5                                             # what the lower end of the lower lip counts: it is no sharp edge
TRUE = .72                                           # log brightness between lips and mouth that proves the mouth open


def labels(st):
    """(N,512,512) labels, and per shot whether the lips are closed wherever they can be seen."""
    f = st.H / f"mouthlabels_{st.tag}.npz"
    if f.exists():
        z = np.load(f)
        return z["lab"], z["shut"]
    z = np.load(st.H / "crop_soft.npz")
    o = {str(n): i for i, n in enumerate(z["names"])}
    A = z["label"][[o[n] for n in st.names]].copy()
    mm = st.mm("L")

    def one(i):
        L = A[i].copy()
        ins, lip = np.isin(L, (26, 27, 28)), np.isin(L, (24, 25))
        c = 9.
        if ins.any() and lip.sum() * mm[i] ** 2 > 40:
            im, k = st.native(i)
            g = np.log(lin(cv2.resize(cv2.GaussianBlur(im, (0, 0), max(.35 * k, .3)), (512, 512),
                interpolation=cv2.INTER_AREA) / 255.) + EPS).mean(2)
            near = cv2.dilate(ins.astype(np.uint8), np.ones((int(8 / mm[i]) + 1,) * 2)) > 0
            b = g[lip & near]
            if len(b) > 10:
                c = np.percentile(np.abs(g[ins] - np.median(b)), 75)
            # not confirmed: each pixel goes to the nearer lip
            if c < TRUE:
                du, dl = (cv2.distanceTransform((L != v).astype(np.uint8), cv2.DIST_L2, 5) if (L == v).any()
                    else np.full(L.shape, 1e3, np.float32) for v in (25, 24))
                L[ins & (du <= dl)] = 25
                L[ins & (du > dl)] = 24
        ins = np.isin(L, (26, 27, 28)).sum() * mm[i] ** 2
        return L, bool(ins < 6 and (L == 25).sum() * mm[i] ** 2 > 30 and (L == 24).sum() * mm[i] ** 2 > 30), c
    with ThreadPoolExecutor(6) as ex:
        r = list(ex.map(one, range(st.N)))
    lab, shut, c = (np.array([x[j] for x in r]) for j in range(3))
    np.savez_compressed(f, lab=lab, shut=shut, contrast=c)
    print(st.tag, "labels not confirmed by the picture:", int((c < TRUE).sum()), "| lips closed where seen:",
        int(shut.sum()), "of", st.N)
    return lab, shut


RINGS = (.2, .45, .7, 1.0)


def throat(P):
    """Closes the mouth behind the lips: rings from the inner rim of the lips back to a throat. P (N,V,3) -> extra points (N,R*32+1,3)."""
    L = P[:, LOOP]
    c = L.mean(1, keepdim=True)
    end = c + (L - c) * .45 + P.new_tensor([0, -.006, -.05])
    R = [L + (end - L) * r for r in RINGS]
    return torch.cat(R + [end.mean(1, keepdim=True) + P.new_tensor([0, 0, -.004])], 1)


def throat_faces(n0):
    k = len(LOOP)
    ids = [LOOP] + [n0 + k * r + np.arange(k) for r in range(len(RINGS))]
    f = []
    for a, b in zip(ids[:-1], ids[1:]):
        for j in range(k):
            j2 = (j + 1) % k
            f += [[a[j], b[j], a[j2]], [a[j2], b[j], b[j2]]]
    return np.array(f + [[ids[-1][j], n0 + k * len(RINGS), ids[-1][(j + 1) % k]] for j in range(k)])


def clip(q, z, w=512.):
    """Crop pixels and depth to what the rasteriser takes."""
    z0, z1 = z.amin(1, keepdim=True), z.amax(1, keepdim=True)
    return torch.stack([((2 * q[..., 0] + 1) / w - 1) * z, ((2 * q[..., 1] + 1) / w - 1) * z, ((z - z0) / (z1 - z0)
        * 1.6 - .8) * z, z], 2).float().contiguous()


class Lips:
    """st the posed heads, E the saved state (jaw, expression), M the head model."""
    COLS = np.arange(-24, 24.1, 2.0)
    STEP = np.arange(-38, 38, .2)

    def __init__(self, st, E, M):
        self.own = None
        self.st, self.M = st, M
        self.X, self.J = T64(st.X), T64(E["J"])
        self.e, self.jaw = T64(E["e"]), T64(E["jaw"])
        self.e0, self.jaw0 = self.e.clone(), self.jaw.clone()
        self.R, self.t, self.f, self.pp = map(T64, (st.R, st.t, st.f, st.pp))
        self.P0 = T64(st.P)
        self.gl = gl()
        F = F0[(F0 < 3931).all(1)]
        self.ns = len(F)
        self.F = torch.tensor(np.concatenate([F, throat_faces(5023)]), dtype=torch.int32, device="cuda").contiguous()
        self.mm = T64(st.mm("L"))
        self.lab, self.shut = labels(st)
        self.up, self.lo = M.lips
        n = self.R[:, :2, 1]
        self.tilt = n.norm(dim=1).clamp_min(.4)
        self.n = n / n.norm(dim=1, keepdim=True)
        self.a = torch.stack([-self.n[:, 1], self.n[:, 0]], 1)
        self.a = self.a * torch.sign((self.a * self.R[:, :2, 0]).sum(1, keepdim=True))
        self.side = self.R[:, :2, 0].norm(dim=1).clamp_min(.35)

    def pose(self, e, jaw):
        Y = self.X + torch.einsum("vie,ne->nvi", self.M.E, e)
        T = torch.einsum("nij,nvj->nvi", expm(jaw), Y - self.J)
        w = self.M.wj[:, None]
        P = w * (T + self.J) + (1 - w) * Y
        return P, T

    def pix(self, P):
        C = torch.einsum("nij,nvj->nvi", self.R, P) + self.t[:, None]
        return self.f[:, None, None] * C[..., :2] / C[..., 2:] + self.pp[:, None], C

    def lines(self, c):
        """Sample points across the mouth, up and down, in crop pixels: (N, cols, steps, 2)."""
        d, t = T64(self.COLS), T64(self.STEP)
        return c[:, None, None] + self.a[:, None, None] * (d[None, :] * (self.side / self.mm)[:, None])[:, :, None,
            None] + self.n[:, None, None] * (t[None] * (self.tilt / self.mm)[:, None])[:, None, :, None]

    def seen(self, pts):
        """Where the labels end: height (steps index) of the upper lip's lower edge, the lower lip's upper and its lower edge, nan if
        hidden or cut by something in front."""
        p = pts.round().long().cpu().numpy()
        N, K, T = p.shape[:3]
        ok = ((p >= 0) & (p < 512)).all(3)
        p = p.clip(0, 511)
        L = np.where(ok, self.lab[np.arange(N)[:, None, None], p[..., 1], p[..., 0]], 255)
        out = np.full((N, K, 3), np.nan)
        inside = np.isin(L, (26, 27, 28))
        reach = 6
        for i in range(N):
            for k in range(K):
                l = L[i, k]
                U, D = np.flatnonzero(l == 25), np.flatnonzero(l == 24)
                if len(U) > 6 and U[0] > 3:
                    b = l[max(U[0] - reach, 0):U[0]]
                    if np.isin(b, (24, 26, 27, 28)).mean() > .5:
                        out[i, k, 0] = U[0]
                if len(D) > 6 and D[-1] < T - 4:
                    b = l[D[-1] + 1:D[-1] + 1 + reach]
                    if np.isin(b, (25, 26, 27, 28)).mean() > .5:
                        out[i, k, 1] = D[-1]
                        if D[0] > reach and (l[D[0] - reach:D[0]] == 3).mean() > .7:
                            out[i, k, 2] = D[0]
        return out

    def drawn(self, P, pts):
        """The same edges in the drawing, with the triangle and corner weights of each."""
        V = torch.cat([P, throat(P)], 1)
        q, C = self.pix(V)
        r, _ = dr.rasterize(self.gl, clip(q, C[..., 2]), self.F, (1024, 1024))
        p = (pts * 2 + .5).round().long().clamp(0, 1023)
        i = torch.arange(len(P), device="cuda")[:, None, None]
        b = r[i, p[..., 1], p[..., 0]]
        f = (b[..., 3].long() - 1).cpu().numpy()
        w = torch.stack([b[..., 0], b[..., 1], 1 - b[..., 0] - b[..., 1]], -1).cpu().numpy()
        hole = (f >= self.ns)
        N, K, T = f.shape
        e = np.full((N, K, 3), np.nan)
        tri = np.zeros((N, K, 3, 3), int)
        ba = np.zeros((N, K, 3, 3))
        Fn = self.F.cpu().numpy()
        for a in range(N):
            for k in range(K):
                h = np.flatnonzero(hole[a, k])
                if len(h) < 2:
                    continue
                h = np.split(h, np.flatnonzero(np.diff(h) > 4) + 1)
                h = max(h, key=len)
                hi, lo = h[-1] + 1, h[0] - 1
                for j, m in ((0, hi), (1, lo)):
                    if 0 <= m < T and 0 <= f[a, k, m] < self.ns:
                        e[a, k, j] = m
                        tri[a, k, j] = Fn[f[a, k, m]]
                        ba[a, k, j] = w[a, k, m]
                if self.own is not None and lo > 8:
                    g = f[a, k, :lo]
                    v = np.where((g >= 0) & (g < self.ns), (self.own[Fn[g.clip(0)]] * w[a, k, :lo]).sum(1), np.nan)
                    on = np.flatnonzero(v < .5)
                    if len(on) and on[-1] + 1 < lo and v[on[-1] + 1] >= .5:
                        m = on[-1] + 1
                        e[a, k, 2], tri[a, k, 2], ba[a, k, 2] = m, Fn[g[m]], w[a, k, m]
        return e, tri, ba, V

    def step(self):
        P, T = self.pose(self.e, self.jaw)
        q, C = self.pix(P)
        N = len(P)
        c = (q[:, self.up].mean(1) + q[:, self.lo].mean(1)) / 2
        pts = self.lines(c)
        z = self.seen(pts)
        e, tri, ba, V = self.drawn(P, pts)
        q_ = q.cpu().numpy()
        u, l = self.up.cpu().numpy(), self.lo.cpu().numpy()
        n, a = self.n.cpu().numpy(), self.a.cpu().numpy()
        col = ((self.COLS[None] * (self.side / self.mm).cpu().numpy()[:, None]))
        shut = np.isnan(e[..., :2]).all(2)
        # mouth shut in the drawing: the facing lip points stand in for the edge
        for i in range(N):
            x = (q_[i, u] + q_[i, l]) / 2 - c[i].cpu().numpy()
            xa = x @ a[i]
            for k in np.flatnonzero(shut[i]):
                j = int(np.argmin(np.abs(xa - col[i, k])))
                if abs(xa[j] - col[i, k]) * float(self.mm[i]) < 2:
                    h = float(x[j] @ n[i]) * float(self.mm[i] / self.tilt[i])
                    m = (h - self.STEP[0]) / .2
                    for d, v in ((0, u[j]), (1, l[j])):
                        e[i, k, d] = m
                        tri[i, k, d] = v
                        ba[i, k, d] = (1, 0, 0)
        r = (z - e) * .2
        good = ~np.isnan(r)
        miss = np.abs(r[good])
        gap = lambda x: np.nanmedian(np.where(np.abs(self.COLS)[None] <= 6, x[..., 0] - x[..., 1], np.nan), 1) * .2
        part = np.isnan(z[..., :2]).any(2, keepdims=True)
        low = np.abs(r[..., 2][good[..., 2]])
        self.stat = (np.median(miss), np.percentile(miss, 90), gap(np.where(part, np.nan, z)), gap(np.where(part, np.nan, e)),
            np.median(low) if len(low) else np.nan)
        self.miss = r
        A = self.M.wj[None, :, None, None] * expm(self.jaw)[:, None] + (1
            - self.M.wj[None, :, None, None]) * torch.eye(3, device="cuda", dtype=torch.float64)
        f = self.f[:, None]
        Z = C[..., 2]

        # d pixel / d (expression, jaw) at points given by corners v (N,m,3) and weights w
        def rows(v, w):
            i = torch.arange(N, device="cuda")[:, None, None]
            Ex = torch.einsum("nmkij,nmkje->nmkie", A[i, v], self.M.E[v])
            tn = T[i, v]
            wj = self.M.wj[v]
            x, y, z_ = tn.unbind(-1)
            o = torch.zeros_like(x)
            sk = torch.stack([o, z_, -y, -z_, o, x, y, -x, o], -1).reshape(*x.shape, 3, 3) * wj[..., None, None]
            Dp = torch.cat([Ex, sk], -1)
            Dp = (Dp * w[..., None, None]).sum(2)
            Dc = torch.einsum("nij,nmje->nmie", self.R, Dp)
            Cp = (C[i, v] * w[..., None]).sum(2)
            return (self.f[:, None, None, None] / Cp[..., 2, None, None]) * (Dc[:, :, :2] - Cp[..., :2, None]
                / Cp[..., 2, None, None] * Dc[:, :, 2:])
        v = torch.tensor(tri.reshape(N, -1, 3), device="cuda")
        w = T64(ba.reshape(N, -1, 3))
        g = torch.tensor(good.reshape(N, -1), device="cuda")
        B = (rows(v, w) * self.n[:, None, :, None]).sum(2) * (self.mm / self.tilt)[:, None, None]
        B = torch.where(g[..., None], B, torch.zeros_like(B))
        y = T64(np.nan_to_num(r).reshape(N, -1))
        W = g / (1 + (y / 6) ** 2) * (30 / g.sum(1, keepdim=True).clamp_min(12)) / .4 ** 2
        W = W * T64([1, 1, LOW]).repeat(y.shape[1] // 3)
        k = self.keep
        B2 = rows(k[None, :, None].expand(N, -1, 1), T64(np.ones((N, len(k), 1)))) * self.mm[:, None, None, None]
        y2 = (self.q0[:, k] - q[:, k]) * self.mm[:, None, None]
        W2 = self.kw * (200 / self.kw.sum(1, keepdim=True).clamp_min(20)) / .5 ** 2
        H = torch.einsum("nma,nm,nmb->nab", B, W, B) + torch.einsum("nmia,nm,nmib->nab", B2, W2, B2)
        G = torch.einsum("nma,nm,nm->na", B, W, y) + torch.einsum("nmia,nm,nmi->na", B2, W2, y2)
        # lips closed wherever they show: closed behind the microphone too
        u_, l_ = self.up[self.near], self.lo[self.near]
        o_ = T64(np.ones((N, len(u_), 1)))
        Bg = (rows(u_[None, :, None].expand(N, -1, 1), o_) - rows(l_[None, :, None].expand(N, -1, 1), o_))
        Bg = (Bg * self.n[:, None, :, None]).sum(2) * (self.mm / self.tilt)[:, None, None]
        rest = (self.X[u_] - self.X[l_])[:, 1][None] * 1e3 - .4
        yg = rest - ((q[:, u_] - q[:, l_]) * self.n[:, None]).sum(2) * (self.mm / self.tilt)[:, None]
        Wg = T64(self.shut)[:, None].expand(-1, len(u_)) * (30 / len(u_)) / .4 ** 2
        H = H + torch.einsum("nma,nm,nmb->nab", Bg, Wg, Bg)
        G = G + torch.einsum("nma,nm,nm->na", Bg, Wg, yg)
        K = self.e.shape[1]
        pr = torch.cat([torch.full((K,), 1 / 1.5 ** 2, device="cuda", dtype=torch.float64),
            T64([1 / .3 ** 2, 1 / .03 ** 2, 1 / .03 ** 2])])
        x = torch.cat([self.e, self.jaw - self.jaw0], 1)
        out = self.M.E[self.rim, 2] * 1e3 / POUT
        out = out.T @ out * (30 / len(self.rim))
        H = H + torch.diag(pr)
        H[:, :K, :K] += out
        G = G - pr * x
        G[:, :K] -= (self.e - self.e0) @ out
        d = torch.linalg.solve(H, G)
        d = d * (3 / d[:, :K].abs().amax(1, keepdim=True).clamp_min(3))
        self.sure = ((g.sum(1) >= 8) | torch.tensor(self.shut, device='cuda')) & (self.kw.sum(1)
            > 40) & torch.isfinite(d).all(1)
        d = torch.where(self.sure[:, None], d, torch.zeros_like(d))
        self.e = self.e + d[:, :K]
        self.jaw = self.jaw + d[:, K:]

    def lip_end(self, P):
        """Where on the head at rest this person's lower lip ends below, mm across and height (k,2): what lies under the ends of the labels
        with the heads at P, mouths as open as they should be. None if hardly ever seen."""
        q, C = self.pix(P)
        pts = self.lines((q[:, self.up].mean(1) + q[:, self.lo].mean(1)) / 2)
        z = self.seen(pts)[..., 2]
        # a mouth torn open pulls the lip thin: those say less where it ends
        jaw = self.jaw.norm(dim=1).cpu().numpy()
        use = self.done.cpu().numpy() & np.isfinite(z).any(1)
        if use.sum() < 5:
            return None
        i, k = np.nonzero(np.isfinite(z) & (use & (jaw <= np.median(jaw[use])))[:, None])
        r, _ = dr.rasterize(self.gl, clip(q, C[..., 2]), self.F[:self.ns].contiguous(), (1024, 1024))
        p = (pts * 2 + .5).round().long().clamp(0, 1023)[i, k, z[i, k].astype(int)]
        b = r[torch.tensor(i, device="cuda"), p[:, 1], p[:, 0]]
        on = b[:, 3] > 0
        w = torch.stack([b[:, 0], b[:, 1], 1 - b[:, 0] - b[:, 1]], 1)[on].double()
        a = (self.X[self.F[(b[on, 3] - 1).long()].long()] * w[..., None]).sum(1).cpu().numpy() * 1e3
        low = a[:, 1] < float(self.X[self.lo, 1].mean()) * 1e3 - 2
        a = a[low]
        x = np.arange(-20, 20.1, 4)
        end = [(c, np.median(a[near, 1])) for c in x for near in [np.abs(a[:, 0] - c) < 3] if near.sum() >= 5]
        return np.array(end) if len(end) >= 3 else None

    def know(self, end):
        """end: see lip_end; from now on it counts where the lower lip ends."""
        if end is not None:
            X = self.X.cpu().numpy() * 1e3
            own = .5 + (X[:, 1] - np.interp(X[:, 0], *end.T)) / 40
            own[(X[:, 0] < end[0, 0] - 3) | (X[:, 0] > end[-1, 0] + 3)] = np.nan
            self.own = np.append(own, np.full(len(LOOP) * len(RINGS) + 1, np.nan))

    def run(self, n=8, log=print):
        self.q0, C = self.pix(self.P0)
        self.rim = torch.unique(torch.cat([self.up, self.lo]))
        self.near = torch.nonzero(self.X[self.up, 0].abs() < .021)[:, 0]
        lp = self.X[torch.cat([self.up, self.lo])]
        far = torch.cdist(self.X, lp).min(1).values
        face = self.M.use & (self.X[:, 2] > self.X[:, 2].max() - .10) & (torch.arange(len(self.X), device="cuda")
            < 3931)
        self.keep = torch.nonzero(face & (far > .010))[::3, 0]
        nn = torch.einsum("nij,nvj->nvi", self.R, normals(self.P0, self.M.faces))
        fc = -(nn * C).sum(2) / C.norm(dim=2)
        self.kw = (fc[:, self.keep] > .2).double() * ((far[self.keep] - .010) / .012).clamp(.05, 1)
        self.kw = self.kw * torch.where(self.M.wj[self.keep] > .5, CHIN, 1.)
        P, _ = self.pose(self.e0, self.jaw0)
        log("  posed again to within mm", round(float((P - self.P0).abs().max()) * 1e3, 4))
        for k in range(n + 1):
            e_, j_ = self.e.clone(), self.jaw.clone()
            self.step()
            m, p, a, b, low = self.stat
            ok = ~np.isnan(a) & ~np.isnan(b)
            if k in (0, 2, n):
                log(f"  round {k}: lip edges off by {m:.2f} mm typically, {p:.2f} at the 90th percentile; opening off by "
                    f"{np.median(np.abs(a - b)[ok]):.2f} mm, end of the lower lip by {low:.2f}")
        self.e, self.jaw = e_, j_
        P, _ = self.pose(self.e, self.jaw)
        q, _ = self.pix(P)
        d_ = (q - self.q0).norm(dim=2)[:, self.keep] * self.mm[:, None]
        av = (d_ * self.kw).sum(1) / self.kw.sum(1).clamp_min(1)
        rm = np.array([np.median(np.abs(x[~np.isnan(x)])) if (~np.isnan(x)).any() else 9 for x in self.miss])
        bad = (av > 1.5) | T64(rm > 2.5).bool()
        self.done = self.sure & ~bad
        self.e = torch.where(bad[:, None], self.e0, self.e)
        self.jaw = torch.where(bad[:, None], self.jaw0, self.jaw)
        log(f"  kept {int(self.done.sum())} of {len(P)} shots; too little to go by in {int((~self.sure).sum())}")
        P, _ = self.pose(self.e, self.jaw)
        # the correction fades out below the chin
        low = (self.X[:, 1] - self.X[self.up, 1].mean())
        w = (1 - ((low - .012) / .02).clamp(0, 1))
        w = torch.where(torch.arange(len(w), device="cuda") < 3931, w * w * (3 - 2 * w), torch.zeros_like(w))
        return self.P0 + (P - self.P0) * w[:, None]


def inner_lip(rings=3):
    """Points of the lips that face into the mouth: a few rings out from the open edge behind the lips."""
    F = F0[(F0 < 3931).all(1)]
    on = np.zeros(5023, bool)
    on[LOOP] = True
    for _ in range(rings):
        on[F[on[F].any(1)]] = True
    return on


def fit_lips(sub):
    """Corrects jaw and expression in eyestate_fit.npz and eyestate_held.npz."""
    M, end = Model(MP), None
    for tag in ("fit", "held"):
        st = State(sub, tag, brows=False)            # its heads are saved again
        f = st.H / f"eyestate_{tag}.npz"
        E = dict(np.load(f))
        print(tag)
        L = Lips(st, E, M)
        P = L.run()
        end = L.lip_end(P) if tag == "fit" else end
        if end is not None:
            L.know(end)
            P = L.run()
        E.update(P=P.cpu().numpy().astype(np.float32), e=L.e.cpu().numpy(), jaw=L.jaw.cpu().numpy(),
            lips_ok=L.done.cpu().numpy())
        np.savez(f, **E)
