"""Judge a head shape by its outline: where the face ends against the background, in every view.

The outline is evidence the shape solver never uses (it looks at skin inside the face), and in a side view it shows the
nose, brow, lips and chin directly, whatever the light or the skin colour does.

For each view the head is drawn at its own pose; along its face outline we look outwards and inwards for the place where
the picture turns from face to background. Only true face-to-background edges count: where hair, a hand or clothing lies
behind or in front, nothing is measured. The pose may then shift a little to fit the outline as well as this shape can, the
same freedom for every shape judged. What is left in ONE view may be pose, expression or a bad edge; what is left at the
same place of the head over MANY views is the shape. Offsets are in mm, positive where the model sticks out too far.
"""
import cv2
import numpy as np
import torch

from .facefit import expm, skew


class Outline:
    """face (N,h,w) soft face coverage 0..1, back (N,h,w) True where the class map says background.
    images: the pictures. A segmenter draws faces a pixel or two too wide, evenly all round, which looks just like a bigger
    head. With the pictures given, it only says where to look and the picture's own edge is what counts."""

    def __init__(self, model, face, back, images=None, up=3, reach=9.0, step=0.25):
        import nvdiffrast.torch as dr
        self.dr, self.gl, self.m = dr, dr.RasterizeCudaContext(), model
        self.face, self.back = face.astype(np.float32), back.astype(np.float32)
        self.h, self.w = face.shape[1:]
        self.img = None if images is None else [i.astype(np.float32) for i in images]
        self.tri = model.faces.cpu().numpy()
        self.up, self.s = up, np.arange(-reach, reach + step / 2, step)

    def edges(self, i, q, n):
        """Signed distance in pixels along n from q to the nearest face-to-background edge (nan where there is none)."""
        x = (q[:, None] + self.s[None, :, None] * n[:, None]).astype(np.float32)
        grab = lambda im, v: cv2.remap(im, x[..., 0], x[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=v)
        f, b = grab(self.face[i], -1), grab(self.back[i], 0)
        k = int(round(2.5 / (self.s[1] - self.s[0])))                       # look 2.5 px to either side of a crossing
        cross = (f[:, :-1] >= 0.5) & (f[:, 1:] < 0.5) & (f[:, 1:] >= 0)
        ins, outs = np.zeros_like(cross), np.zeros_like(cross)
        ins[:, k:] = f[:, :-1 - k] > 0.8
        outs[:, :-k] = (b[:, 1 + k:] > 0.5) & (f[:, 1 + k:] >= 0)
        ok = cross & ins & outs
        d = np.where(ok, np.abs(self.s[:-1]), np.inf); j = d.argmin(1); r = np.arange(len(q))
        a, c = f[r, j], f[r, j + 1]
        at = self.s[j] + (a - 0.5) / np.maximum(a - c, 1e-6) * (self.s[1] - self.s[0])
        at = np.where(np.isfinite(d[r, j]), at, np.nan)
        return at if self.img is None else self.sharpen(i, q, n, at)

    def sharpen(self, i, q, n, at, contrast=25.0):
        """Moves each edge to where the picture is halfway between the colour inside and the colour outside. nan where the
        two hardly differ (contrast in 8-bit colour units) or the change is no single clean step."""
        s = np.arange(-7, 5.01, 0.25); a = np.nan_to_num(at)
        x = (q[:, None] + (a[:, None] + s[None])[..., None] * n[:, None]).astype(np.float32)
        c = cv2.remap(self.img[i], x[..., 0], x[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(len(q), len(s), -1)
        ci, co = np.median(c[:, s <= -5], 1), np.median(c[:, s >= 3], 1); g = ci - co; size = np.linalg.norm(g, axis=1)
        v = ((c - co[:, None]) * g[:, None]).sum(2) / np.maximum(size, 1e-3)[:, None] ** 2             # 1 inside, 0 outside
        cr = (v[:, :-1] >= 0.5) & (v[:, 1:] < 0.5); j = cr.argmax(1); r = np.arange(len(q))
        e = s[j] + (v[r, j] - 0.5) / np.maximum(v[r, j] - v[r, j + 1], 1e-6) * 0.25
        ok = np.isfinite(at) & (size > contrast) & (cr.sum(1) == 1) & (np.abs(e + 1) < 3.5)
        return np.where(ok, a + e, np.nan)

    def contour(self, C, f, pp):
        """The drawn head's outer outline: pixels, outward normals, the 3 mesh vertices and weights behind each point."""
        H, W = self.h * self.up, self.w * self.up
        z = C[:, 2]; q = f * C[:, :2] / z[:, None] + pp; zc = z.mean()
        clip = torch.stack([(2 * q[:, 0] / (self.w - 0) + 1 / self.w - 1) * z, (2 * q[:, 1] / self.h + 1 / self.h - 1) * z, (z - zc) / 0.4 * z, z], 1)
        r, _ = self.dr.rasterize(self.gl, clip[None].float().contiguous(), self.m.faces.int().contiguous(), (H, W))
        r = r[0]; on = (r[..., 3] > 0).byte().cpu().numpy()
        cs, _ = cv2.findContours(on, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs: return None
        c = max(cs, key=len)[:, 0]; n = len(c)
        at = r[torch.tensor(c[:, 1].astype(np.int64), device=r.device), torch.tensor(c[:, 0].astype(np.int64), device=r.device)].cpu().numpy()
        fid = at[:, 3].astype(int) - 1; uv = at[:, :2]
        g = cv2.getGaussianKernel(25, 4.0)[:, 0]; pad = np.arange(-12, n + 12) % n         # smooth away the pixel steps
        p = np.stack([np.convolve(c[pad, a].astype(float), g, "valid") for a in (0, 1)], 1)
        t = np.roll(p, -3, 0) - np.roll(p, 3, 0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        nr = np.stack([t[:, 1], -t[:, 0]], 1)
        look = np.round(c + 4 * nr).astype(int).clip(0, [W - 1, H - 1])
        nr *= np.where(on[look[:, 1], look[:, 0]].mean() > 0.5, -1, 1)                     # outward
        xy = (c + 0.5 * nr + 0.5) / self.up - 0.5                                          # the outer rim of the last pixel
        inside = (c > 2).all(1) & (c < [W - 3, H - 3]).all(1)
        k = np.flatnonzero(inside)[:: self.up]
        F = self.tri[fid[k]]
        return xy[k], nr[k], F, np.c_[uv[k], 1 - uv[k].sum(1)]

    def evidence(self, fit, on_face, sig=0.5, most=160, reach=6.0):
        """Outline equations for facefit.Fit.line: at most `most` points per view, each good to sig pixels."""
        m, N = self.m, fit.N; X = m.neutral(fit.b, fit.D); dev = m.dev
        F, ba, n, to, w = np.zeros((N, most, 3), np.int64), np.zeros((N, most, 3)), np.zeros((N, most, 2)), np.zeros((N, most)), np.zeros((N, most))
        ba[..., 0] = 1; left = []
        for a in range(0, N, 12):
            v = slice(a, min(a + 12, N)); C = fit.project(v, X)[3]
            for i in range(v.start, v.stop):
                o = self.contour(C[i - a], float(fit.lf[i].exp()), fit.pp[i])
                if o is None: continue
                q, nr, f, b = o; d = self.edges(i, q, nr); k = np.flatnonzero(on_face[f].all(1) & (np.abs(d) < reach))        # nan drops out
                if len(k) > most: k = k[np.linspace(0, len(k) - 1, most).astype(int)]
                j = slice(0, len(k)); F[i, j], ba[i, j], n[i, j] = f[k], b[k], nr[k]
                to[i, j] = ((q[k] + d[k, None] * nr[k]) * nr[k]).sum(1); w[i, j] = 1 / sig ** 2; left.append(d[k])
        self.left = np.concatenate(left) if left else np.zeros(0)
        t = lambda x: torch.tensor(x, device=dev)
        return dict(F=t(F), ba=t(ba), n=t(n), to=t(to), w=t(w))

    def fit_view(self, i, P, R, t, f, pp, on_face, rounds=6, turn=2.0, scale=0.02, sig=0.7):
        """P head-frame vertices (n,3). Nudges R, t to the outline; returns the leftover offsets.
        on_face (n,) bool: the vertices whose outline counts. turn (deg) and scale: how far the pose may reasonably be off."""
        R0, t0 = R.clone(), t.clone(); dev = P.device; out = None
        w0 = torch.zeros(3, device=dev, dtype=torch.float64)
        for r in range(rounds + 1):
            C = P @ R.T + t
            o = self.contour(C, f, pp)
            if o is None: return None
            q, n, F, ba = o
            k = on_face[F].all(1)
            if k.sum() < 15: return None
            q, n, F, ba = q[k], n[k], F[k], ba[k]
            d = self.edges(i, q, n); ok = np.isfinite(d)
            X = (C[torch.tensor(F, device=dev)] * torch.tensor(ba, device=dev)[..., None]).sum(1)
            mm = (X[:, 2] / f).cpu().numpy() * 1000
            out = dict(mm=-d * mm, px=d, F=F, ba=ba, q=q, n=n, R=R, t=t, ok=ok)
            if r == rounds or ok.sum() < 15: break
            Xk, nk, dk = X[ok], torch.tensor(n[ok], device=dev), torch.tensor(d[ok], device=dev)
            J = torch.zeros(len(Xk), 2, 3, device=dev, dtype=torch.float64)
            J[:, 0, 0] = J[:, 1, 1] = f / Xk[:, 2]; J[:, :, 2] = -f * Xk[:, :2] / Xk[:, 2:] ** 2
            J = torch.einsum("ni,nij->nj", nk, J)
            A = torch.cat([torch.einsum("nj,njk->nk", J, -skew(Xk - t)), J], 1)
            w = 1 / (1 + (dk / (2 * sig)) ** 2) ** 2 / sig ** 2 / self.up                   # neighbours are not independent
            s = torch.tensor([np.radians(turn)] * 3 + [0.05, 0.05, scale * float(t0[2])], device=dev, dtype=torch.float64)
            x0 = torch.cat([w0, t - t0])
            H = A.T @ (A * w[:, None]) + torch.diag(1 / s ** 2); g = A.T @ (w * dk) - x0 / s ** 2
            x = torch.linalg.solve(H, g)
            R = expm(x[:3]) @ R; t = t + x[3:]; w0 = w0 + x[:3]
        out["turned"] = float(torch.rad2deg(torch.arccos((((R @ R0.T).trace() - 1) / 2).clamp(-1, 1))))
        return out


def gather(outline, fit, on_face, **kw):
    """Outline offsets of every view of a finished pose fit (facefit.Fit)."""
    m = outline.m; X = m.neutral(fit.b, fit.D); res = []
    for i in range(fit.N):
        P = m.posed(X, fit.b, fit.e[i:i + 1], fit.jaw[i:i + 1])[0][0]
        res.append(outline.fit_view(i, P, fit.R[i], fit.t[i], float(fit.lf[i].exp()), fit.pp[i], on_face, **kw))
    return res


def patches(X, on_face, mm=6.0):
    """Cuts the scored part of the head into patches about mm across, left and right sides together: patch per vertex."""
    Y = X * [1, 1, 1] - [np.median(X[on_face, 0]), 0, 0]; Y[:, 0] = np.abs(Y[:, 0]); I = np.flatnonzero(on_face)
    c = [I[Y[I, 2].argmax()]]; d = np.linalg.norm(Y[I] - Y[c[0]], axis=1)
    while d.max() > mm * 1e-3:
        c.append(I[d.argmax()]); d = np.minimum(d, np.linalg.norm(Y[I] - Y[c[-1]], axis=1))
    out = np.full(len(X), -1); out[I] = np.linalg.norm(Y[I][:, None] - Y[c][None], axis=2).argmin(1)
    return out, np.array(c)


def by_place(res, place, n_places, least=4):
    """(views, places) median offset in mm of each view at each place of the head. place (n,) int per vertex, -1 = none."""
    T = np.full((len(res), n_places), np.nan)
    for i, o in enumerate(res):
        if o is None: continue
        v = o["F"][np.arange(len(o["F"])), o["ba"].argmax(1)]; b = np.where(o["ok"], place[v], -1)
        for k in np.unique(b[b >= 0]):
            x = o["mm"][b == k]
            if len(x) >= least: T[i, k] = np.median(x)
    return T


def persistent(T, least=6):
    """What stays the same over the views at each place: median over views, nan with too few views."""
    n = np.isfinite(T).sum(0); out = np.full(T.shape[1], np.nan); k = n >= least
    if k.any(): out[k] = np.nanmedian(T[:, k], 0)
    return out
