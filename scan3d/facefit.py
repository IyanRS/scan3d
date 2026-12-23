"""One head shape from many views, solved together with every view's camera, pose and expression.

Input: for each view, where a network says each vertex of a morphable head lands in the crop, and how sure it is.
Unknowns, all in one Gauss-Newton system (views eliminated by the Schur complement):
  shared    shape code b
  per view  rotation, translation, log focal length, jaw rotation, expression code e
The crop's place in its video frame gives the principal point: a lens looks through the middle of the FRAME, not of the
crop. Shape, pose and focal length trade off against each other (a long nose close to a wide lens and a longer nose far
from a long lens look much alike in one view), so solving them in turns stalls; solving them jointly over many views
does not.

`Model.add_modes` lets the shape leave the morphable model, smoothly, inside the same solve. `Pixels` replaces the network's
landings by the picture itself: each view is aligned to the skin texture averaged over the other views.

The head model comes from an .npz the user makes from their own copy of FLAME (non-commercial licence, not included here):
template (V,3), shape (V,3,300), expr (V,3,100), faces, uvs, uv_faces, use (vertices of head and jaw skin), jaw_weight (V),
jaw_joint (3), jaw_joint_dirs (3,300), balls (2,2: vertex range of each eyeball), in metres.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree


def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0], -v[..., 1], v[..., 0], z], -1).reshape(*v.shape[:-1], 3, 3)


def expm(w):
    return torch.linalg.matrix_exp(skew(w))


def across(V, F, k=24):
    """For every vertex of V, the point of the surface that faces it across the middle plane x = 0: (corners, weights)."""
    P, T = V * [-1, 1, 1], V[F]; _, J = cKDTree(T.mean(1)).query(P, k); n = len(P)
    best, fi, ba = np.full(n, np.inf), np.zeros(n, int), np.zeros((n, 3))
    for j in J.T:
        a, u, v = T[j, 0], T[j, 1] - T[j, 0], T[j, 2] - T[j, 0]; p = P - a; dot = lambda x, y: (x * y).sum(1)
        uu, uv, vv, pu, pv = dot(u, u), dot(u, v), dot(v, v), dot(p, u), dot(p, v); D = uu * vv - uv * uv + 1e-30
        s, t = (vv * pu - uv * pv) / D, (uu * pv - uv * pu) / D
        w = np.stack([1 - s - t, s, t], 1).clip(0); w /= w.sum(1, keepdims=True)
        d = np.linalg.norm((w[..., None] * T[j]).sum(1) - P, axis=1); g = d < best
        best[g], fi[g], ba[g] = d[g], j[g], w[g]
    return F[fi], ba


class Model:
    """template (n,3), shape (n,3,B), expr (n,3,E), jaw weight (n,), jaw joint (3,) and its shape directions (3,B)."""

    def __init__(self, npz, dev="cuda", n_shape=300, n_expr=50):
        d = np.load(npz)
        t_ = lambda x: torch.tensor(x, device=dev, dtype=torch.float64); t = lambda k: t_(d[k])
        self.v, self.S, self.E = t("template"), t("shape")[..., :n_shape], t("expr")[..., :n_expr]
        self.wj, self.J, self.Jd = t("jaw_weight"), t("jaw_joint"), t("jaw_joint_dirs")[:, :n_shape]
        self.faces = torch.tensor(d["faces"].astype(np.int64), device=dev)
        self.use = torch.tensor(d["use"].astype(bool), device=dev)
        self.dev = dev
        # at rest the lips touch: pairs of points facing each other across the mouth line
        w, X = d["jaw_weight"], d["template"]; skin = d["use"].astype(bool); lo, up = np.flatnonzero(skin & (w > 0.5)), np.flatnonzero(skin & (w < 0.5))
        dist, j = cKDTree(X[lo]).query(X[up]); near = (dist < 0.004) & (X[up, 2] > X[:, 2].max() - 0.05)
        self.lips = (torch.tensor(up[near], device=dev), torch.tensor(lo[j[near]], device=dev))
        F = d["faces"].astype(np.int64); ids = np.flatnonzero(skin); new = -np.ones(len(X), int); new[ids] = np.arange(len(ids))
        c, ba = across(X[ids], new[F[skin[F].all(1)]]); self.pair = (torch.tensor(ids, device=dev), torch.tensor(ids[c], device=dev), t_(ba))
        # each eyeball: its points and the lid points resting on it
        self.balls = []
        if "balls" in d:
            for a, b in d["balls"]:
                c = X[a:b].mean(0); out = X - c; g = np.linalg.norm(out, axis=1) - np.linalg.norm(X[a:b] - c, axis=1).mean()
                lid = np.flatnonzero(skin & (np.abs(g) < 0.0015) & (out[:, 2] > 0))
                self.balls.append((slice(int(a), int(b)), torch.tensor(lid, device=dev), t_(out[lid] / np.linalg.norm(out[lid], axis=1, keepdims=True))))
        self.prior = torch.ones(n_shape, device=dev, dtype=torch.float64)      # relative weight per shared unknown
        self.fine = slice(0, 0)                      # which of them are fine detail of the face
        self.uv = torch.tensor(d["uvs"], device=dev, dtype=torch.float32) if "uvs" in d else None
        self.uvf = torch.tensor(d["uv_faces"].astype(np.int32), device=dev) if "uvs" in d else None

    def uneven(self, A):
        """A field over the vertices (n,3,...) minus its mirror image, over the scalp: zero for an even head.
        Only there: a jaw or cheek that is uneven in the pictures is uneven (it changes sides when the footage is mirrored)."""
        i, c, w = self.pair; k = self.v[i, 1] > 0.05; i, c, w = i[k], c[k], w[k]; flip = torch.tensor([-1.0, 1, 1], device=self.dev, dtype=A.dtype).reshape(1, 3, *[1] * (A.dim() - 2))
        return A[i] - flip * (A[c] * w.reshape(-1, 3, *[1] * (A.dim() - 1))).sum(1)

    def bumps(self, A, r=0.02):
        """A field over the vertices (n,3,...) minus its own mean within 2 cm, on the scalp
        (FLAME's own frame: from the hairline up)."""
        X = self.v.cpu().numpy(); ids = self.pair[0].cpu().numpy(); on = ids[X[ids, 1] > 0.05]
        near = cKDTree(X[ids]).query_ball_point(X[on], r)
        return torch.stack([A[int(i)] - A[torch.tensor(ids[j], device=self.dev)].mean(0) for i, j in zip(on, near)])

    def add_modes(self, k=150, mm=1.0, eye_mm=1.0):
        """Free-form shape on top of the model: the k smoothest wave patterns of the mesh, along x, y and z, solved with
        everything else. mm: how far a typical point may move before it costs as much as one unit of shape code.
        The eyeballs are not bent: each moves as a whole with the lids around it, and eye_mm further by itself."""
        n = len(self.v); ids = np.flatnonzero(self.use.cpu().numpy()); U, lam = self.waves(ids, k)
        G = np.zeros((n, 3, 3 * k))
        W = np.zeros((n, k)); W[ids] = U * mm * 1e-3
        for ball, lid, _ in self.balls: W[ball] = W[lid.cpu().numpy()].mean(0)
        for a in range(3):
            G[:, a, a * k:(a + 1) * k] = W
        pr = np.tile(1 + lam / lam[k // 4], 3)       # rougher patterns cost more
        own = np.zeros((n, 3, 3 * len(self.balls)))
        for j, (ball, _, _) in enumerate(self.balls):
            for a in range(3): own[ball, a, 3 * j + a] = eye_mm * 1e-3
        return self.append(np.concatenate([G, own], 2), np.concatenate([pr, np.ones(own.shape[2])]))

    def add_face_modes(self, k=200, mm=0.7, wide=0.065, high=0.085, up=0.03):
        """Finer patterns on the front of the face alone. Those of the whole head are centimetres wide: too wide for the
        groove above the lip or the rim of a lip. They fade out towards the edge of an oval around the nose."""
        X = self.v.cpu().numpy(); u, l = self.lips; c = X[torch.cat([u, l]).cpu().numpy()]; c = c[np.abs(c[:, 0]).argmin()]
        r = np.hypot((X[:, 0] - c[0]) / wide, (X[:, 1] - c[1] - up) / high)
        ids = np.flatnonzero(self.use.cpu().numpy() & (r < 1) & (X[:, 2] > c[2] - 0.06)); U, lam = self.waves(ids, k)
        W = np.zeros((len(X), k)); W[ids] = U * mm * 1e-3 * np.clip((1 - r[ids]) / 0.25, 0, 1)[:, None]
        G = np.zeros((len(X), 3, 3 * k))
        for a in range(3): G[:, a, a * k:(a + 1) * k] = W
        self.fine = slice(len(self.prior), len(self.prior) + 3 * k)
        return self.append(G, np.tile(1 + lam / lam[k // 4], 3))

    def waves(self, ids, k):
        """The k smoothest patterns over the points ids of the mesh, each of rms 1 (len(ids),k), and how rough each is."""
        F = self.faces.cpu().numpy(); new = -np.ones(len(self.v), int); new[ids] = np.arange(len(ids)); f = new[F]; f = f[(f >= 0).all(1)]
        X = self.v.cpu().numpy()[ids]; I, J, W = [], [], []
        area = np.zeros(len(ids))
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            u, v = X[f[:, a]] - X[f[:, c]], X[f[:, b]] - X[f[:, c]]
            cr = np.linalg.norm(np.cross(u, v), axis=1).clip(1e-12); w = ((u * v).sum(1) / cr).clip(0.05, 10) / 2
            I += [f[:, a], f[:, b]]; J += [f[:, b], f[:, a]]; W += [w, w]; np.add.at(area, f[:, a], cr / 6)
        I, J, W = map(np.concatenate, (I, J, W)); A = sp.csr_matrix((W, (I, J)), (len(ids),) * 2)
        L = sp.diags(np.asarray(A.sum(1))[:, 0]) - A; M = sp.diags(area.clip(area.max() * 1e-6))
        lam, U = eigsh(L.tocsc(), k=k, M=M.tocsc(), sigma=-1.0, v0=np.random.default_rng(0).normal(size=len(ids)))
        U = U * np.sign(U[np.abs(U).argmax(0), np.arange(k)])                      # the same patterns every run
        return U / np.sqrt((U ** 2).mean(0)), np.maximum(lam, 0)

    def append(self, G, prior):
        """More shape unknowns: G (n,3,B), the cost of each."""
        t = lambda x: torch.tensor(x, device=self.dev, dtype=torch.float64)
        self.S = torch.cat([self.S, t(G)], 2); self.prior = torch.cat([self.prior, t(prior)])
        self.Jd = torch.cat([self.Jd, torch.zeros(3, G.shape[2], device=self.dev, dtype=torch.float64)], 1)
        return self

    def neutral(self, b, D=None):
        X = self.v + self.S @ b
        return X if D is None else X + D

    def posed(self, X, b, e, jaw):
        """X (n,3), e (N,E), jaw (N,3) -> per view (N,n,3) head-frame vertices, their turn dP/dX, and dP/d(jaw)."""
        J = self.J + self.Jd @ b
        Y = X + torch.einsum("vie,ne->nvi", self.E, e)
        Rj = expm(jaw)
        w = self.wj[:, None]
        turned = torch.einsum("nij,nvj->nvi", Rj, Y - J)
        P = w * (turned + J) + (1 - w) * Y
        A = w[..., None] * Rj[:, None] + (1 - w[..., None]) * torch.eye(3, device=self.dev, dtype=X.dtype)
        return P, A, -w[..., None] * skew(turned)               # left-multiplied update of the jaw


def normals(X, F):
    """X (N,n,3) -> unit vertex normals."""
    fn = torch.linalg.cross(X[:, F[:, 1]] - X[:, F[:, 0]], X[:, F[:, 2]] - X[:, F[:, 0]])
    n = torch.zeros_like(X)
    for k in range(3):
        n.index_add_(1, F[:, k], fn)
    return n / n.norm(dim=2, keepdim=True).clamp_min(1e-12)


class Fit:
    """uv (N,n,2) and sigma (N,n) in crop pixels, pp (N,2) principal point in crop pixels, f0 first focal guess(es)."""

    def __init__(self, model, uv, sigma, pp, f0, W_shape=30.0, W_expr=30.0, W_jaw=10.0, W_focal=100.0, robust=3.0,
                 fix_focal=False, D=None, facing=0.2, stride=3, lips_mm=0.3, lids_mm=0.2, W_shut=1e6, even_mm=None, bone_mm=None):
        self.m, dev = model, model.dev
        t = lambda a: torch.tensor(np.asarray(a), device=dev, dtype=torch.float64)
        self.uv, self.sg, self.pp = t(uv), t(sigma), t(pp)
        N = self.N = len(uv)
        self.f0 = t(np.broadcast_to(f0, N).copy())
        self.lf = self.f0.log()
        self.lips = 0.0 if lips_mm is None or D is not None else 1.0 / (lips_mm * 1e-3) ** 2
        self.lids = 0.0 if not lids_mm or D is not None else 1.0 / (lids_mm * 1e-3) ** 2
        # under the hair nothing says how the skull runs: take it as even left to right as heads mostly are
        self.even = None
        if even_mm and D is None:
            G = model.uneven(model.S).reshape(-1, model.S.shape[2]); r = model.uneven(model.v).reshape(-1)
            i = model.pair[0]; i = i[model.v[i, 1] > 0.05]; c = model.v[i] - model.v[i].mean(0)                     # measured against the head's own size, or
            G = G - r[:, None] * (torch.einsum("vi,vij->j", c, model.S[i]) / (c * c).sum())     # shrinking it would count as evening it out
            self.even = (G.T @ G / (even_mm * 1e-3) ** 2, G.T @ r / (even_mm * 1e-3) ** 2)
        # under the hair the pictures show the hairstyle, not the head: the skull differs from the average one smoothly
        self.bone = None
        if bone_mm and D is None: B = model.bumps(model.S).reshape(-1, model.S.shape[2]); self.bone = B.T @ B / (bone_mm * 1e-3) ** 2
        self.W = dict(shape=W_shape, expr=W_expr, jaw=W_jaw, focal=W_focal)
        self.robust, self.fix_focal, self.facing, self.stride = robust, fix_focal, facing, stride
        self.b = torch.zeros(model.S.shape[2], device=dev, dtype=torch.float64)
        self.e = torch.zeros(N, model.E.shape[2], device=dev, dtype=torch.float64)
        self.jaw = torch.zeros(N, 3, device=dev, dtype=torch.float64)
        self.D = None if D is None else t(D)
        self.line = None              # outline and lid evidence, see silhouette.Outline.evidence and eyes.Lids
        self.rest = []                # distances fixed at rest: (vertex, vertex, unit direction, metres)
        self._pnp()
        self.jaw_w = self.W["jaw"] + W_shut * torch.exp(-((self.mouth() - 1.5).clamp_min(0) / 1.5) ** 2)

    def mouth(self):
        """How far the lips are apart in each view, in mm beyond how they rest, from the landings alone. A jaw that
        hangs a little open in every view and a chin that stands forward at rest look the same: only the lips tell
        them apart. Where they touch, the jaw is at rest."""
        u, l = self.m.lips; k = self.m.v[u, 0].abs() < 0.012; u, l = u[k], l[k]
        up = self.R[:, :2, 1]; n = up.norm(dim=1)
        z = torch.einsum("nj,vj->nv", self.R[:, 2], self.m.v[u]).mean(1) + self.t[:, 2]
        d = torch.einsum("nvi,ni->nv", self.uv[:, u] - self.uv[:, l], up / n[:, None]).median(1).values
        return d * z / self.lf.exp() / n.clamp_min(0.3) * 1e3 - float((self.m.v[u] - self.m.v[l])[:, 1].median()) * 1e3

    def _pnp(self):
        X = self.m.v[self.m.use].cpu().numpy()
        R, T = [], []
        for i in range(self.N):
            f = float(self.f0[i]); K = np.array([[f, 0, float(self.pp[i, 0])], [0, f, float(self.pp[i, 1])], [0, 0, 1.]])
            u = self.uv[i][self.m.use].cpu().numpy()
            _, r, tt = cv2.solvePnP(X, u, K, None, flags=cv2.SOLVEPNP_EPNP)
            _, r, tt = cv2.solvePnP(X, u, K, None, r, tt, True, flags=cv2.SOLVEPNP_ITERATIVE)
            R.append(cv2.Rodrigues(r)[0]); T.append(tt[:, 0])
        self.R = torch.tensor(np.array(R), device=self.m.dev); self.t = torch.tensor(np.array(T), device=self.m.dev)

    def project(self, v, X):
        """Views v (a slice): camera-frame vertices, pixels, and what the derivatives need."""
        P, A, dj = self.m.posed(X, self.b, self.e[v], self.jaw[v])
        C = torch.einsum("nij,nvj->nvi", self.R[v], P) + self.t[v][:, None]
        q = self.lf[v].exp()[:, None, None] * C[..., :2] / C[..., 2:] + self.pp[v][:, None]
        return P, A, dj, C, q

    def weights(self, v, P, C, q):
        """Per view and vertex: 1 / sigma^2, zero where turned away, small where the network is far off."""
        n = torch.einsum("nij,nvj->nvi", self.R[v], normals(P, self.m.faces))
        see = self.m.use & (-(n * C).sum(2) / C.norm(dim=2) > self.facing)
        z2 = ((self.uv[v] - q) ** 2).sum(2) / self.sg[v] ** 2
        return see / self.sg[v] ** 2 / (1 + z2 / self.robust ** 2) ** 2

    def edge_rows(self, v, A, dj, C, q):
        """One equation per outline point: along the outline's normal the head must end where the picture's face ends.
        Sliding along the outline costs nothing. Weighted rows for (shape, view unknowns, residual)."""
        L = self.line; F, ba, nr = L["F"][v], L["ba"][v], L["n"][v]; n, M = F.shape[:2]
        at = lambda x: torch.gather(x.reshape(n, x.shape[1], -1), 1, F.reshape(n, -1, 1).expand(-1, -1, x[0, 0].numel())).reshape(n, M, 3, *x.shape[2:])
        X = (at(C) * ba[..., None]).sum(2); f, z = self.lf[v].exp()[:, None], X[..., 2]
        p = f[..., None] * X[..., :2] / z[..., None]; r = L["to"][v] - ((p + self.pp[v][:, None]) * nr).sum(2)
        g = torch.cat([nr * (f / z)[..., None], -(nr * p).sum(2, keepdim=True) / z[..., None]], 2)       # d(offset)/d(camera point)
        w = L["w"][v] / (1 + r ** 2 * L["w"][v] / self.robust ** 2) ** 2      # what counts as an outlier: the noise alone
        if "say" in L: w = w * L["say"][v]                                   # how much a kind of evidence has to say: after that
        gA = torch.einsum("nmi,nij,nmkjl->nmkl", g, self.R[v], at(A)) * ba[..., None]
        Js = torch.einsum("nmkl,nmklb->nmb", gA.float(), self.m.S.float()[F])
        turn = torch.einsum("nmi,nmij->nmj", g, -skew(X - self.t[v][:, None]))
        jw = torch.einsum("nmi,nij,nmkjl,nmk->nml", g, self.R[v], at(dj), ba)
        Jl = torch.cat([turn, g, (nr * p).sum(2, keepdim=True), jw, torch.einsum("nmkl,nmkle->nme", gA, self.m.E[F])], 2).float()
        s = w.sqrt().float()[..., None]
        return Js * s, Jl * s, r.float()[..., None] * s

    def step(self, damp=1e-3, chunk=12):
        B, Ne = len(self.b), self.e.shape[1]
        X, dev = self.m.neutral(self.b, self.D), self.m.dev
        nl, k = 10 + Ne, torch.nonzero(self.m.use)[:, 0][::self.stride]
        Sk, Ek = self.m.S[k], self.m.E[k]
        Ws = self.W["shape"] * self.m.prior; H = torch.diag(Ws); g = -Ws * self.b
        if self.lips:                      # an open mouth is a movement, never the shape, however often it is seen
            u, l = self.m.lips; G = (self.m.S[u] - self.m.S[l]).reshape(-1, B)
            H = H + self.lips * G.T @ G; g = g - self.lips * G.T @ (G @ self.b)
        if self.bone is not None: H = H + self.bone; g = g - self.bone @ self.b
        if self.even is not None: H = H + self.even[0]; g = g - self.even[1] - self.even[0] @ self.b
        if self.lids:                      # lids lie on the eyeball: they may slide over it, not lift off or sink in
            for ball, lid, out in self.m.balls:
                G = torch.einsum("vi,vib->vb", out, self.m.S[lid] - self.m.S[ball].mean(0))
                H = H + self.lids * G.T @ G; g = g - self.lids * G.T @ (G @ self.b)
        for u, l, way, far in self.rest:   # firm: hundreds of points from half-closed eyes pull the other way
            G = way @ (self.m.S[u] - self.m.S[l]); W = 1.0 / 0.00001 ** 2
            H = H + W * torch.outer(G, G); g = g + W * G * (far - way @ (X[u] - X[l]))
        back, cost, tot = [], 0.0, 0.0
        for a in range(0, self.N, chunk):
            v = slice(a, min(a + chunk, self.N)); n = v.stop - a
            P, A, dj, C, q = self.project(v, X)
            w = self.weights(v, P, C, q)[:, k] * self.stride
            edge = None if self.line is None else self.edge_rows(v, A, dj, C, q)
            r, A, dj, C, q = (self.uv[v] - q)[:, k], A[:, k], dj[:, k], C[:, k], q[:, k]
            f, z = self.lf[v].exp()[:, None], C[..., 2]
            dq = torch.zeros(n, len(k), 2, 3, device=dev, dtype=torch.float64)
            dq[..., 0, 0] = dq[..., 1, 1] = f / z
            dq[..., 2] = -f[..., None] * C[..., :2] / z[..., None] ** 2
            dR = dq @ self.R[v][:, None]; dA = (dR @ A).float()
            Js = torch.einsum("nmij,mjb->nmib", dA, Sk.float())
            Jl = torch.cat([dq @ -skew(C - self.t[v][:, None]), dq, (q - self.pp[v][:, None])[..., None], dR @ dj], 3).float()
            Jl = torch.cat([Jl, torch.einsum("nmij,mjb->nmib", dA, Ek.float())], 3)
            # single precision for the big products only: they steer the step, the residuals decide where it ends
            sw = w.sqrt().float()[..., None]
            Js = (Js * sw[..., None]).reshape(n, -1, B); Jl = (Jl * sw[..., None]).reshape(n, -1, nl)
            rr = (r.float() * sw).reshape(n, -1, 1)
            if edge is not None: Js, Jl, rr = (torch.cat(x, 1) for x in zip((Js, Jl, rr), edge))
            Hl, gl = (Jl.mT @ Jl).double(), (Jl.mT @ rr).double()
            p = torch.zeros(n, nl, device=dev, dtype=torch.float64); pr = torch.zeros_like(p)
            p[:, 6] = 1e12 if self.fix_focal else self.W["focal"]
            pr[:, 6] = 0 if self.fix_focal else -self.W["focal"] * (self.lf[v] - self.f0[v].log())
            p[:, 7:10] = self.jaw_w[v][:, None]; pr[:, 7:10] = -self.jaw_w[v][:, None] * self.jaw[v]
            p[:, 10:] = self.W["expr"]; pr[:, 10:] = -self.W["expr"] * self.e[v]
            Hl = Hl + torch.diag_embed(p + damp * Hl.diagonal(dim1=1, dim2=2)); gl = gl + pr[..., None]
            Hsl = (Js.mT @ Jl).double()
            Y = torch.cholesky_solve(torch.cat([Hsl.mT, gl], 2), torch.linalg.cholesky(Hl))
            Jf = Js.reshape(-1, B)
            H = H + (Jf.T @ Jf).double() - (Hsl @ Y[..., :B]).sum(0)
            g = g + (Jf.T @ rr.reshape(-1)).double() - (Hsl @ Y[..., B:])[..., 0].sum(0)
            back.append(Y); cost = cost + (rr.double() ** 2).sum(); tot = tot + (w > 0).sum()
        db = torch.linalg.solve(H, g)
        self.b = self.b + db
        Y = torch.cat(back); d = Y[..., -1] - Y[..., :-1] @ db
        self.R = expm(d[:, :3]) @ self.R; self.t = self.t + d[:, 3:6]
        self.lf = self.lf + d[:, 6].clamp(-0.3, 0.3)
        self.jaw = self.jaw + d[:, 7:10]; self.e = self.e + d[:, 10:]
        mv = (self.m.S @ db).norm(dim=1)[self.m.use].median() * 1000
        return float((cost / tot / 2) ** 0.5), float(mv)

    def run(self, iters=30, tol=0.01):
        for it in range(iters):
            c, mv = self.step(1e-2 if it < 5 else 1e-4)
            if it > 5 and mv < tol and self.D is None: break          # mv is how far the shape moved: a fixed one never does
        self.info = dict(iters=it + 1, rms=c, moved_mm=mv)
        return self

    def neutral(self):
        return self.m.neutral(self.b, self.D).cpu().numpy()

    def as_filmed(self, views=None):
        """The shape with the views' mean expression and jaw: what a scan taken at that moment shows."""
        v = slice(None) if views is None else views
        return self.m.posed(self.m.neutral(self.b, self.D), self.b, self.e[v].mean(0, keepdim=True), self.jaw[v].mean(0, keepdim=True))[0][0].cpu().numpy()


class Pixels:
    """Image evidence: how far each view's picture is from where the current head says its skin should be.

    Every view is laid out on the head's texture map, and each view is compared with the mean of the OTHERS drawn at its
    own pose AND in its own light. The dense flow between the two is where the shape, pose or lens is still wrong.
    Light: in the log domain a picture is skin colour plus shading; shading is a smooth function of the surface direction,
    one per view, solved together with the skin colour, robustly, so cast shadows and highlights count as outliers."""

    def __init__(self, model, images, size=640, masks=None, light=True, shadow=0.0, detail=8.0):
        self.light, self.shadow, self.detail = light, shadow, detail
        import nvdiffrast.torch as dr
        self.dr, self.m, self.gl, self.size = dr, model, dr.RasterizeCudaContext(), size
        self.h, self.w = images[0].shape[:2]
        self.img = [self.norm(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)) for i in images]
        if masks is not None:         # only skin may speak: no microphone, hand, hair or open mouth
            self.img = [(g, v * cv2.erode((k > 0).astype(np.uint8), np.ones((3, 3)))) for (g, v), k in zip(self.img, masks)]
        t = np.stack([i for i, _ in self.img]); self.t = torch.tensor(t, device=model.dev, dtype=torch.float32)[:, None]
        self.lg = torch.tensor(np.stack([np.log(cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 0.7) + 8) for i in images]), device=model.dev)[:, None]
        self.valid = torch.tensor(np.stack([v for _, v in self.img]), device=model.dev, dtype=torch.float32)[:, None]
        uv = torch.cat([model.uv * 2 - 1, torch.zeros_like(model.uv[:, :1]), torch.ones_like(model.uv[:, :1])], 1)
        self.F = model.faces.int()
        self.F = self.F[model.use[model.faces].all(1)]; keep = model.use[model.faces].all(1)
        self.uvf = model.uvf[keep]
        r, _ = dr.rasterize(self.gl, uv[None].contiguous(), self.uvf.contiguous(), (size, size))
        self.rt = r; self.on = r[0, ..., 3] > 0

    @staticmethod
    def norm(g, s=12.0):
        g = g.astype(np.float32); ok = (cv2.GaussianBlur((g > 3).astype(np.float32), (0, 0), 3) > 0.98).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), 0.7)
        m = cv2.GaussianBlur(g, (0, 0), s); d = np.sqrt(cv2.GaussianBlur((g - m) ** 2, (0, 0), s)) + 2.0
        return np.clip((g - m) / d, -3, 3), ok

    @staticmethod
    def b8(x):
        return np.clip(x * 42 + 128, 0, 255).astype(np.uint8)

    @staticmethod
    def _flow(ref, im, ok):
        """Flow from the drawn reference to the picture and how well they match after it: (4,h,w) dx, dy, match, inside."""
        out = np.zeros((4,) + im.shape, np.float32); out[2] = -1
        ys, xs = np.nonzero(ok)
        if len(ys) < 500: return out
        y0, y1, x0, x1 = max(ys.min() - 20, 0), ys.max() + 21, max(xs.min() - 20, 0), xs.max() + 21
        ref, im, ok = ref[y0:y1, x0:x1], im[y0:y1, x0:x1], ok[y0:y1, x0:x1]
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); dis.setFinestScale(0); dis.setVariationalRefinementIterations(10)
        fl = dis.calc(Pixels.b8(ref).copy(), Pixels.b8(im).copy(), None)
        yy, xx = np.mgrid[:im.shape[0], :im.shape[1]].astype(np.float32)
        wr = cv2.remap(im, xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_LINEAR)
        o = ok.astype(np.float32); G = lambda x: cv2.GaussianBlur(x, (0, 0), 6); n0 = G(o) + 1e-6
        ma, mb = G(ref * o) / n0, G(wr * o) / n0
        ncc = (G(ref * wr * o) / n0 - ma * mb) / np.sqrt((G(ref * ref * o) / n0 - ma ** 2).clip(1e-3) * (G(wr * wr * o) / n0 - mb ** 2).clip(1e-3))
        out[:, y0:y1, x0:x1] = np.stack([fl[..., 0], fl[..., 1], np.where(ok, ncc, -1), cv2.erode(o, np.ones((5, 5)))])
        return out

    @staticmethod
    def shading_basis(n):
        """Smooth functions of a unit direction up to third order: (...,3) -> (...,16)."""
        x, y, z = n.unbind(-1); o = torch.ones_like(x)
        return torch.stack([o, x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1, x * y * z, z * (x * x - y * y),
                            x * (x * x - 3 * y * y), y * (3 * x * x - y * y), x * (5 * z * z - 1), y * (5 * z * z - 1), z * (5 * z * z - 3)], -1)

    def relight(self, tex, wt, nrm, rounds=6, soft=0.12):
        """tex (N,T,T) log pictures on the map, wt weights, nrm (N,T,T,3) -> each view's own shading (N,T,T), the skin
        layers tex - shading, and the robust weights (small in cast shadow and highlight)."""
        N = len(tex); on = torch.nonzero(self.on.reshape(-1))[:, 0]; L, w = tex.reshape(N, -1)[:, on], wt.reshape(N, -1)[:, on]
        B = self.shading_basis(torch.nn.functional.normalize(nrm, dim=-1)).reshape(N, -1, 16)[:, on]; k = slice(None, None, 5)
        a = torch.zeros(len(on), device=tex.device); rob = torch.ones_like(L); c = None
        for r in range(rounds):
            W = (w * rob)[:, k]; Bk = B[:, k]
            A = torch.einsum("nti,nt,ntj->nij", Bk, W, Bk) + torch.eye(16, device=tex.device) * (1e-3 * W.sum(1).clamp_min(1))[:, None, None]
            c = torch.linalg.solve(A, torch.einsum("nti,nt,nt->ni", Bk, W, L[:, k] - a[k])[..., None])
            sh = (B @ c)[..., 0]; e = L - sh
            a = (w * rob * e).sum(0) / (w * rob).sum(0).clamp_min(1e-6)
            rob = 1 / (1 + ((e - a) / soft) ** 2)
        full = lambda v: torch.zeros(N, tex[0].numel(), device=tex.device).index_copy_(1, on, v).reshape(tex.shape)
        return full(sh), full(e), full(w * rob), full(torch.where(w > 0, rob, torch.ones_like(rob)))

    @staticmethod
    def norm_in(g, ok, s=8.0):
        """Local normalisation that looks only inside the mask."""
        o = ok.astype(np.float32); G = lambda x: cv2.GaussianBlur(x, (0, 0), s); n = G(o) + 1e-4
        g = np.where(ok, g, 0).astype(np.float32); m = G(g) / n; v = G(((g - m) * o) ** 2) / n
        return np.where(ok, np.clip((g - m) / (np.sqrt(v) + 0.012), -3, 3), 0).astype(np.float32)

    @torch.no_grad()
    def flows(self, fit, near=0.6):
        """-> (N,n,2) displacement in pixels at every vertex, (N,n) match quality (-1..1, nan where unseen)."""
        dr, m, N = self.dr, self.m, fit.N
        X = m.neutral(fit.b, fit.D); P, _, _, C, q = fit.project(slice(0, N), X)
        nr = torch.einsum("nij,nvj->nvi", fit.R, normals(P, m.faces))
        fc = (-(nr * C).sum(2) / C.norm(dim=2)).float()
        dirs = -torch.einsum("nji,nj->ni", fit.R, fit.t); dirs = dirs / dirs.norm(dim=1, keepdim=True)
        z = C[..., 2]; z0, z1 = z[:, m.use].min(1).values[:, None], z[:, m.use].max(1).values[:, None]
        zn = ((z - z0) / (z1 - z0) * 1.6 - 0.8)
        clip = torch.stack([((2 * q[..., 0] + 1) / self.w - 1) * z, ((2 * q[..., 1] + 1) / self.h - 1) * z, zn * z, z], 2).float().contiguous()
        tex, wt, ras, nm = [], [], [], []
        Pn = normals(P, m.faces).float(); src = self.lg if self.light else self.t
        for i in range(N):
            r, _ = dr.rasterize(self.gl, clip[i:i + 1], self.F.contiguous(), (self.h, self.w)); ras.append(r)
            depth, _ = dr.interpolate(z[i, :, None].float()[None].contiguous(), r, self.F)
            depth = torch.where(r[..., 3:] > 0, depth, torch.full_like(depth, 1e6))
            at = torch.cat([q[i].float(), z[i, :, None].float(), fc[i, :, None]], 1)[None].contiguous()
            g, _ = dr.interpolate(at, self.rt, self.F)
            grid = torch.stack([(2 * g[..., 0] + 1) / self.w - 1, (2 * g[..., 1] + 1) / self.h - 1], 3)
            S = lambda a, mode="bilinear": torch.nn.functional.grid_sample(a, grid, mode=mode, align_corners=False)[0, 0]
            vis = (g[0, ..., 2] < S(depth.permute(0, 3, 1, 2), "nearest") + 0.004) & self.on
            nm.append(dr.interpolate(Pn[i:i + 1].contiguous(), self.rt, self.F)[0][0]); tex.append(S(src[i:i + 1])); wt.append(vis * S(self.valid[i:i + 1]) * ((g[0, ..., 3] - 0.25).clamp_min(0)) ** 2)
        tex, wt = torch.stack(tex), torch.stack(wt)
        if self.light: shade, tex, wt, clean = self.relight(tex, wt, torch.stack(nm))
        del nm
        uvc = m.uv[None].contiguous(); out = torch.zeros(N, len(m.v), 2, device=m.dev); qual = torch.full((N, len(m.v)), float("nan"), device=m.dev)
        self.show = []
        nx = torch.nn.functional.grid_sample
        refs, oks = [], []
        for i in range(N):
            a = ((dirs @ dirs[i]).float().clamp_min(0) - near).clamp_min(0) + 0.02; a[i] = 0      # nearer views count more
            W = torch.einsum("j,jxy->xy", a, wt); M = torch.einsum("j,jxy->xy", a, wt * tex) / W.clamp_min(1e-6)
            uvp, _ = dr.interpolate(uvc, ras[i], self.uvf.contiguous())
            samp = lambda t: dr.texture(t[None, ..., None].contiguous(), uvp.contiguous(), filter_mode="linear")[0, ..., 0]
            ok = (samp((W > 1e-3).float()) > 0.99) & (ras[i][0, ..., 3] > 0)
            ok &= self.valid[i, 0] > 0
            if self.light:
                M = M + shade[i]
                if self.shadow > 0:                           # optional: compare nothing in cast shadow or glare (cost more than it gave)
                    ok &= samp(torch.nn.functional.avg_pool2d(clean[i][None, None], 5, 1, 2)[0, 0]) > self.shadow
            refs.append(torch.where(ok, samp(M), src[i, 0])); oks.append(ok)                   # outside: nothing to align
        refs, oks, ims = torch.stack(refs).cpu().numpy(), torch.stack(oks).cpu().numpy(), src[:, 0].cpu().numpy()
        if self.light:
            with ThreadPoolExecutor(4) as ex:
                refs = np.stack(list(ex.map(self.norm_in, refs, oks, [self.detail] * N))); ims = np.stack(list(ex.map(self.norm_in, ims, oks, [self.detail] * N)))
        with ThreadPoolExecutor(4) as ex:
            res = list(ex.map(self._flow, refs, ims, oks))
        for i in range(N):
            stack = torch.tensor(res[i], device=m.dev)[None]
            grid = torch.stack([(2 * q[i, :, 0] + 1) / self.w - 1, (2 * q[i, :, 1] + 1) / self.h - 1], 1).float()[None, None]
            v = nx(stack, grid, align_corners=False)[0, :, 0].T
            zi = torch.where(ras[i][..., 3] > 0, dr.interpolate(z[i, :, None].float()[None].contiguous(), ras[i], self.F)[0][..., 0], 1e6)
            see = (v[:, 3] > 0.99) & (fc[i] > 0.3) & m.use & (z[i].float() < nx(zi[None], grid, mode="nearest", align_corners=False)[0, 0, 0] + 0.004)
            out[i] = v[:, :2]; qual[i] = torch.where(see, v[:, 2], torch.full_like(v[:, 2], float("nan")))
            if i % max(1, N // 6) == 0: self.show.append(np.hstack([self.b8(ims[i]), self.b8(np.where(oks[i], refs[i], -3))]))
        return out.double(), qual

    def refine(self, fit, uv0, rounds=6, sig=0.35, sig_net=4.0, inner=4, log=print, match=0.5, reach=8.0, outline=None, quiet=None, tune=None):
        """Alternate: measure flows at the current head, solve everything for them. outline: a function of the fit that
        gives the outline evidence at the current head, measured anew each round. quiet: vertices the flow says nothing
        about. The flow compares a view with the others laid out by the current head, so a feature the head has in the
        wrong place still looks consistent: where something else knows the feature (the lids), the flow must not hold it.
        tune(fit, px): called each round with how far the pictures are from each other."""
        if fit.N < 2: return fit                              # views are matched with each other: one alone says nothing
        for k in range(rounds):
            d, ql = self.flows(fit)
            _, _, _, _, q = fit.project(slice(0, fit.N), self.m.neutral(fit.b, fit.D))
            good = (ql > match) & (d.norm(dim=2) < reach)
            if quiet is not None: good = good & ~quiet
            fit.uv = torch.where(good[..., None], q + d, uv0)
            if tune is not None: tune(fit, float(d.norm(dim=2)[good].median()) if good.any() else 9.0)
            fit.sg = torch.where(good, sig / ql.clamp(0.5, 1).double() ** 2, torch.full_like(fit.sg, sig_net))
            if outline is not None: fit.line = outline(fit)
            for _ in range(inner): c, mv = fit.step(1e-3)
            log(f"#   pixels round {k + 1}: flow median {float(d.norm(dim=2)[good].median()):.2f} px, 90th {float(d.norm(dim=2)[good].quantile(0.9)) if good.sum() < 1e7 else 0:.2f}; matched {float(good.sum() / (~ql.isnan()).sum()):.0%} of {int((~ql.isnan()).sum())}; last move {mv:.3f} mm")
        return fit
