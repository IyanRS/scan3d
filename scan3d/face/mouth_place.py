"""Places an average set of teeth in the mouth from every open-mouth shot at once: size, position and tilt of both rows, then
each shot's own jaw angle. teeth_fit.py takes it from there, tooth by tooth."""
import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch

from ..facefit import Model, expm
from . import mouth_parts as mp
from .common import F0, MP, State, T32, T64, gl, lin
from .lips import inner_lip, labels, throat, throat_faces

FEW = 3                                              # shots with teeth needed to say anything about them
N_, MM = 128, 62.0                                   # size of the mouth pictures, pixels and mm
TINT = (1.0, .42, .40, .30)                          # brightness of tooth, gum, tongue, palate
FALL = 24.0                                          # mm behind the lips over which the light falls off


class Shots:
    """Upright pictures of the mouth, 62 mm wide, with what may be compared."""
    def __init__(self, sub, tag):
        st = State(sub, tag)
        E = st.mouth()
        M = Model(MP)
        LAB, shut_ = labels(st)
        up, lo = (x.cpu().numpy() for x in M.lips)
        self.st = st
        tilt = np.linalg.norm(st.R[:, :2, 1], axis=1)
        mm = st.mm("L")
        self.lipz = st.X[np.r_[up, lo]][:, 2].max()
        self.jaw = E["jaw"]
        self.J, self.slide = E["J"], E["slide"]
        G = np.arange(N_)
        xx, yy = np.meshgrid(G, G)
        self.ids, self.A, I_, K_, Q_ = [], [], [], [], []
        cf = st.H / f"mouth_shots_{tag}.npz"
        key = float(np.abs(st.P).sum())
        old = np.load(cf, allow_pickle=True) if cf.exists() else None
        old = old if old is not None and float(old["key"]) == key else None
        for i in range(st.N if old is None else 0):
            L = LAB[i]
            ok = E["lips_ok"][i] and np.isin(L, (26, 27)).sum() * mm[i] ** 2 > 20
            if not ok:
                continue
            n = st.R[i][:2, 1] / tilt[i]
            a = np.array([-n[1], n[0]])
            a = a * np.sign(a @ st.R[i][:2, 0])
            c = st.q[i, np.r_[up, lo]].mean(0)
            k = MM / N_ / mm[i]
            p = c + a * ((xx - N_ / 2 + .5) * k)[..., None] - n * ((yy - N_ / 2 + .5) * k)[..., None]
            im, f = st.native(i)
            q = ((p + .5) * f - .5).astype(np.float32)
            sm = cv2.GaussianBlur(im, (0, 0), max(.45 * k * f, .01)) if k * f > .8 else im
            ph = cv2.remap(sm, q[..., 0], q[..., 1], cv2.INTER_LINEAR)
            l = cv2.remap(L, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv2.INTER_NEAREST)
            m = np.isin(l, (26, 27, 28))
            for x in range(N_):
                U, D = np.flatnonzero(l[:, x] == 25), np.flatnonzero(l[:, x] == 24)
                if len(U) > 2 and len(D) > 2 and U[-1] < D[0] - 2 and np.isin(l[U[-1] + 1:U[-1] + 4, x],
                        (26, 27, 28)).any() and np.isin(l[D[0] - 3:D[0], x], (26, 27, 28)).any():
                    m[U[-1] + 1:D[0], x] = True
            m = cv2.erode(m.astype(np.uint8), np.ones((3, 3))) > 0
            if m.sum() < 150:
                continue
            self.ids.append(i)
            self.A.append((c, a, n, k))
            I_.append(ph)
            K_.append(m)
            Q_.append(f / mm[i])
        if old is None:
            np.savez(cf, key=key, ids=np.array(self.ids), A=np.array([np.r_[x[0], x[1], x[2], x[3]] for x in self.A]),
                I=np.array(I_), K=np.array(K_), Q=np.array(Q_))
        else:
            self.ids, I_, K_, Q_ = old["ids"], old["I"], old["K"], old["Q"]
            self.A = [(x[:2], x[2:4], x[4:6], x[6]) for x in old["A"]]
        self.ids = np.array(self.ids)
        if not len(self.ids):                        # no mouth is ever open: nothing more to prepare
            self.ids = self.ids.astype(int)
            return
        self.im = np.array(I_)
        self.mask = T32(np.array(K_))
        self.q = np.array(Q_)
        self.lum = T32(lin(self.im[..., 1] / 255.))
        self.R, self.t = T32(st.R[self.ids]), T32(st.t[self.ids])
        self.f, self.pp = T32(st.f[self.ids]), T32(st.pp[self.ids])
        self.jaw = self.jaw[self.ids]
        self.turn(np.zeros(len(self.ids)))
        self.Jt, self.slide = T32(self.J), T32(self.slide[self.ids])
        self.gl = gl()
        self.P = T32(st.P[self.ids])
        F = F0[(F0 < 3931).all(1)]
        self.ns = len(F)
        self.Fs = torch.tensor(np.concatenate([F, throat_faces(5023)]), dtype=torch.int32, device="cuda").contiguous()
        self.c, self.a, self.n = [T32(np.array([x[j] for x in self.A])) for j in range(3)]
        self.k = T32([x[3] for x in self.A])
        self.hole = self.cover()

    def turn(self, add, dy=None, pitch=None):
        """Per shot: jaw further open (deg), upper row up (mm), upper row tipped (deg, back teeth up)."""
        n = len(self.ids)
        j = self.jaw.copy()
        self.add = np.asarray(add, float)
        self.dy = np.zeros(n) if dy is None else np.asarray(dy, float)
        self.pt = np.zeros(n) if pitch is None else np.asarray(pitch, float)
        j[:, 0] += np.radians(self.add)
        self.Rj = expm(T64(j)).float()
        a = np.zeros((n, 3))
        a[:, 0] = np.radians(self.pt)
        self.Ru = expm(T64(a)).float()
        self.uy = T32(np.c_[np.zeros(n), self.dy * 1e-3, np.zeros(n)])

    def clip(self, P, sel=slice(None)):
        C = torch.einsum("nij,nvj->nvi", self.R[sel], P) + self.t[sel][:, None]
        q = self.f[sel][:, None, None] * C[..., :2] / C[..., 2:] + self.pp[sel][:, None] - self.c[sel][:, None]
        u = torch.stack([(q * self.a[sel][:, None]).sum(2), -(q * self.n[sel][:, None]).sum(2)],
            2) / self.k[sel][:, None, None] / N_ * 2
        z = C[..., 2]
        z0, z1 = z.amin(1, keepdim=True), z.amax(1, keepdim=True)
        return torch.stack([u[..., 0] * z, u[..., 1] * z, ((z - z0) / (z1 - z0) * 1.6 - .8) * z, z], 2).contiguous()

    def zof(self, P):
        return torch.einsum("nj,nvj->nv", self.R[:, 2], P)[..., None] + self.t[:, 2, None, None]

    def cover(self):
        """Where the inside of the mouth shows, and how far away what the head itself shows there is: the teeth are drawn where
        they are nearer."""
        V = torch.cat([self.P, throat(self.P)], 1)
        r, _ = dr.rasterize(self.gl, self.clip(V), self.Fs, (N_ * 2, N_ * 2))
        t = r[..., 3].long() - 1
        F = self.Fs.long()
        inn = torch.tensor(inner_lip(), device="cuda")
        inn = torch.cat([inn, torch.ones(V.shape[1] - 5023, dtype=torch.bool, device="cuda")])[F].all(1)
        z, _ = dr.interpolate(self.zof(V).contiguous(), r, self.Fs)
        self.zlim = torch.where(t >= self.ns, torch.full_like(z[..., 0], 9.), z[..., 0])
        h = ((t >= 0) & inn[t.clamp_min(0)])
        self.open = h
        return torch.nn.functional.avg_pool2d(h[:, None].float(), 2)[:, 0]

    def posed(self, V, J):
        v = T32(V)
        w = torch.einsum("nij,vj->nvi", self.Rj, v - self.Jt) + self.Jt + self.slide[:, None]
        u = v[~torch.tensor(J, device="cuda")]
        pv = torch.stack([u[:, 0].mean(), u[:, 1].min(), u[:, 2].max()])
        w2 = torch.einsum("nij,vj->nvi", self.Ru, v - pv) + pv + self.uy[:, None]
        return torch.where(torch.tensor(J, device="cuda")[None, :, None], w, w2).contiguous()

    def template(self, B):
        """How bright the drawn mouth is, tooth 1, dark inside 0, falling off with depth behind the lips."""
        V, F, K, W, J = B
        P = self.posed(V, J)
        r, db = dr.rasterize(self.gl, self.clip(P), torch.tensor(F, dtype=torch.int32, device="cuda").contiguous(),
            (N_ * 2, N_ * 2))
        fn = torch.linalg.cross(P[:, F[:, 1]] - P[:, F[:, 0]], P[:, F[:, 2]] - P[:, F[:, 0]])
        vn = torch.zeros_like(P)
        for j in range(3):
            vn.index_add_(1, torch.tensor(F[:, j], device="cuda"), fn)
        vn = torch.nn.functional.normalize(vn, dim=2)
        cam = torch.einsum("nji,nvj->nvi", self.R, torch.nn.functional.normalize(torch.einsum("nij,nvj->nvi", self.R,
            P) + self.t[:, None], dim=2))
        sh = .45 + .55 * (vn * cam).sum(2).abs()
        b = T32(TINT)[torch.tensor(K, device="cuda")][None] * torch.exp(-(self.lipz - T32(V)[:, 2]).clamp_min(0)[None]
            * 1e3 / FALL) * sh
        o, _ = dr.interpolate(torch.cat([b[..., None], self.zof(P)], 2).contiguous(), r,
            torch.tensor(F, dtype=torch.int32, device="cuda").contiguous())
        w_ = self.open & (r[..., 3] > 0) & (o[..., 1] < self.zlim)
        o = torch.where(w_, o[..., 0], torch.where(self.zlim > 8, 0., .22))[..., None]
        return torch.nn.functional.avg_pool2d(o.permute(0, 3, 1, 2), 2)[:, 0]


def smooth(x, sg):
    n = int(3 * sg) + 1
    g = torch.exp(-torch.arange(-n, n + 1, device="cuda").float() ** 2 / 2 / sg ** 2)
    g = g / g.sum()
    y = torch.nn.functional.conv2d(x[:, None], g[None, None, None], padding=(0, n))
    return torch.nn.functional.conv2d(y, g[None, None, :, None], padding=(n, 0))[:, 0]


def signal(x, m, sg):
    d = smooth(m, sg).clamp_min(.05)
    y = smooth(x * m, sg) / d
    n = m.sum((1, 2)).clamp_min(1)
    u = (y * m).sum((1, 2)) / n
    y = (y - u[:, None, None]) * m
    return y / ((y ** 2).sum((1, 2)) / n).sqrt().clamp_min(1e-4)[:, None, None]


def corr(s, B, sg=1.0, hole=True):
    m = s.mask * (s.hole > .5) if hole else s.mask
    a, b = signal(s.template(B), m, sg), signal(s.lum.sqrt(), m, sg)
    return ((a * b).sum((1, 2)) / m.sum((1, 2)).clamp_min(1)).cpu().numpy(), m


def solve(s, p, dev, free, loose, step, sg, rounds, start, log=print, name=""):
    """Gauss-Newton with numeric derivatives on the normalised pictures."""
    x = np.r_[p, dev.ravel()].astype(float)
    x0 = start
    mk = lambda x: mp.build(x[:len(p)], x[len(p):].reshape(28, 4))
    m = s.mask * (s.hole > .5)
    ph = signal(s.lum.sqrt(), m, sg)
    n = m.sum((1, 2)).clamp_min(1)
    q = T32(np.clip(s.q, .5, 3))
    w = q / n
    lam = 1.0
    f = lambda x: signal(s.template(mk(x)), m, sg)
    cost = lambda r, x: float((w[:, None, None] * (r / (1 + (r / 1.5) ** 2).sqrt()) ** 2).sum()) + float(
        (((x - x0)[free] / loose[free]) ** 2).sum()) * PR
    PR = .012 * len(s.ids)
    y = f(x)
    c = cost(ph - y, x)
    c0 = c
    for k in range(rounds):
        r = ph - y
        h = (w[:, None, None] / (1 + (r / 1.5) ** 2) ** 2 * m)
        Jm = torch.stack([(f(x + step[j] * (np.arange(len(x)) == j)) - f(x - step[j] * (np.arange(len(x)) == j))) / (2
            * step[j]) for j in free]).flatten(1)
        H = (Jm * h.flatten()) @ Jm.T
        g = (Jm * h.flatten()) @ r.flatten()
        H, g = H.cpu().numpy().astype(float), g.cpu().numpy().astype(float)
        g = g - PR * (x - x0)[free] / loose[free] ** 2
        H = H + np.diag(PR / loose[free] ** 2)
        for t in range(5):
            d = np.linalg.solve(H + lam * np.diag(np.diag(H)) * .1, g)
            d = d * min(1, 1 / np.abs(d / loose[free]).max().clip(1e-9))
            xn = x.copy()
            xn[free] += d
            yn = f(xn)
            cn = cost(ph - yn, xn)
            if cn < c:
                gain = c - cn
                x, y, c, lam = xn, yn, cn, max(lam / 3, 1e-3)
                break
            lam *= 5
        else:
            break
        if gain < 1e-4 * c:
            break
    log(f"  {name}: cost {c0:.3f} -> {c:.3f} in {k + 1} rounds")
    return x[:len(p)], x[len(p):].reshape(28, 4), np.linalg.inv(H)


def jaws(s, p, dev, sg=1.0, sds=(3.0, 1.5, 4.0), rounds=3):
    """Each shot's own jaw angle and small shift and tip of the upper row, one after the other, from its picture alone."""
    m = s.mask * (s.hole > .5)
    ph = signal(s.lum.sqrt(), m, sg)
    n = m.sum((1, 2)).clamp_min(1)
    B = mp.build(p, dev)
    N = len(s.ids)
    x = np.zeros((3, N))
    G = (np.arange(-9, 9.1, 1.5), np.arange(-4, 4.1, .5), np.arange(-9, 9.1, 1.5))
    like = lambda x: (((signal(s.template(B), m, sg) * ph).sum((1, 2)) / n).cpu().numpy()
        - .03 * sum((x[j] / sds[j]) ** 2 for j in range(3)))
    for r in range(rounds):
        for j in (1, 0, 2):
            C = []
            at = G[j] if r == 0 else x[j] + np.arange(-2, 2.1)[:, None] * (G[j][1] - G[j][0]) * (.5 if r == 1
                else .25)
            for a in at:
                y = x.copy()
                y[j] = a
                s.turn(*y)
                C.append(like(y))
            k = np.array(C).argmax(0)
            x[j] = at[k] if r == 0 else at[k, np.arange(N)]
    s.turn(*x)
    return s.add


def place_mouth(sub):
    """mouthfit.npz: p1 the average mouth in place (mouth_parts.NAMES), turn_fit and turn_held each shot's jaw (deg), rise and tip
    of the upper row."""
    tr, te = Shots(sub, "fit"), Shots(sub, "held")
    dev = np.zeros((28, 4))
    if len(tr.ids) < FEW:
        print(f"teeth show in only {len(tr.ids)} shots: an average mouth instead")
        still = {"turn_" + x.st.tag: np.zeros((x.st.N, 3)) for x in (tr, te)}
        np.savez(tr.st.H / "mouthfit.npz", p=mp.START, dev=dev, p1=mp.START, **still)
        return
    step = np.r_[[.01, .3, .3, .3, .01, 1.5, 1, .3, .3, .01, 1.5, 1], np.tile([.3, .3, 3, 3], 28)]
    loose = np.r_[mp.LOOSE, np.tile([1.0, 1.0, 10, 6], 28)]
    near = lambda x, p: f"{np.median(corr(x, mp.build(p, dev))[0]):.3f}" if len(x.ids) else "none"
    say = lambda t, p: print(f"  {t:16s} likeness to the photo: fitted {near(tr, p)}, unseen {near(te, p)}", flush=True)
    x0 = np.r_[mp.START, dev.ravel()]
    p = mp.START.copy()
    say("average mouth", p)
    m = tr.mask * (tr.hole > .5)
    ph = signal(tr.lum.sqrt(), m, 2.0)
    w = T32(np.clip(tr.q, .5, 3))
    area = m.sum((1, 2)).clamp_min(1)
    like = lambda x: float(((signal(tr.template(mp.build(x, dev)), m, 2.0) * ph).sum((1, 2)) / area * w).sum() / w.sum())
    # a coarse look over height and depth of each row first: the fine solve only sees a few mm
    for _ in range(2):
        for a, b, A, B in ((7, 8, np.arange(-4, 11, 2.), np.arange(-4, 9, 3.)), (2, 3, np.arange(-6, 7, 2.), np.arange(-4, 11, 2.))):
            G = np.array([[like(np.r_[p[:a], y, z, p[b + 1:]]) for z in B] for y in A])
            y, z = np.unravel_index(G.argmax(), G.shape)
            p[a], p[b] = A[y], B[z]
    x0[[2, 3, 7, 8]] = p[[2, 3, 7, 8]]
    say("moved", p)
    free = np.arange(12)
    for sg, rounds, name in ((2.0, 8, "coarse"), (1.0, 10, "fine")):
        p, dev, _ = solve(tr, p, dev, free, loose, step, sg, rounds, x0, name=name)
    jaws(tr, p, dev)
    p, dev, _ = solve(tr, p, dev, free, loose, step, 1.0, 8, x0, name="with each shot's jaw")
    jaws(tr, p, dev)
    if len(te.ids):
        jaws(te, p, dev)
    say("in place", p)
    turn = {}
    for x in (tr, te):
        v = np.zeros((x.st.N, 3))
        if len(x.ids):
            v[x.ids] = np.c_[x.add, x.dy, x.pt]
        turn["turn_" + x.st.tag] = v
    np.savez(tr.st.H / "mouthfit.npz", p=p, dev=dev, p1=p, **turn)
