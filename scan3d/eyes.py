"""Eyelids as evidence for the head fit: where a landmark network sees the lid edges, the model's lid edges must run.

A landmark on a lid says how far up or down the edge is, not how far along it, so each one pulls the model's edge only
across itself (the same kind of equation as an outline point, see facefit.Fit.edge_rows).

Blinks: eyes that are half closed in many frames must not make a half-closed face. The face at rest gets its eyes as open
as this person usually holds them when they are open; closing them is a movement of each frame.
"""
import numpy as np
import torch

from .facefit import normals

# Sapiens' 308 landmarks: (upper lid, lower lid) of the person's left and right eye, and the middle of each iris
UPPER = (np.arange(96, 113), np.arange(120, 137))
LOWER = (np.arange(144, 161), np.arange(161, 178))
IRIS = (272, 281)


class Lids:
    """kp (N,308,3) landmarks in crop pixels with a score, noise (N,308) their spread in pixels.
    curves: per eye (left, right) the vertices along the upper and the lower lid edge, inner corner to outer."""

    def __init__(self, model, kp, noise, curves, sig=0.5, most=3.0, open_at=0.8, weight=5.0, shut=0.7):
        self.m, self.kp, self.noise = model, np.asarray(kp, float), np.asarray(noise, float)
        self.curves, self.sig, self.most, self.open_at, self.weight, self.shut = curves, sig, most, open_at, weight, shut

    def around(self, mm=6.0):
        """Vertices within mm of a lid edge, where blinks and the moving iris spoil every other kind of evidence."""
        E = self.m.v[torch.tensor(sorted({i for c in self.curves for part in c for i in part}), device=self.m.dev)]
        return torch.cdist(self.m.v, E).min(1).values < mm * 1e-3

    def evidence(self, fit, facing=0.35):
        """Equations for Fit.line, and sets Fit.rest: how open the eyes are at rest."""
        m, N, dev = self.m, fit.N, self.m.dev; X = m.neutral(fit.b, fit.D)
        P, _, _, C, q = fit.project(slice(0, N), X)
        n3 = torch.einsum("nij,nvj->nvi", fit.R, normals(P, m.faces)); see = (-(n3 * C).sum(2) / C.norm(dim=2)).cpu().numpy(); q = q.cpu().numpy()
        M = sum(len(a) for a in UPPER + LOWER)
        F, ba, nr, to, w = np.zeros((N, M, 3), np.int64), np.zeros((N, M, 3)), np.zeros((N, M, 2)), np.zeros((N, M)), np.zeros((N, M))
        ba[..., 0] = 1; left = []; rest = []
        for e, (up, lo) in enumerate(self.curves):
            seen = see[:, up + lo].mean(1) > facing; good = np.zeros((N, 2), bool)
            for part, (ids, cur) in enumerate(((UPPER[e], up), (LOWER[e], lo))):
                cur = np.asarray(cur); j0 = sum(len(a) for a in (UPPER + LOWER)[:e + 2 * part])
                a, b = q[:, cur[:-1]], q[:, cur[1:]]                                                        # (N,s,2) pieces of the edge
                p = self.kp[:, ids, :2]; d = b - a; L2 = (d ** 2).sum(2).clip(1e-9)
                t = np.einsum("nksi,nsi->nks", p[:, :, None] - a[:, None], d) / L2[:, None]; tc = t.clip(0, 1)
                off = p[:, :, None] - (a[:, None] + tc[..., None] * d[:, None]); s = (off ** 2).sum(3).argmin(2)
                I, J = np.mgrid[:N, :len(ids)]; tt, ts = t[I, J, s], tc[I, J, s]
                end = ((s == 0) & (tt < 0)) | ((s == len(cur) - 2) & (tt > 1))                              # beyond the ends of the edge
                nn = np.stack([-d[I, s, 1], d[I, s, 0]], 2) / np.sqrt(L2[I, s])[..., None]
                ok = seen[:, None] & ~end & (self.kp[:, ids, 2] > 0.5) & (self.noise[:, ids] < self.most)
                k = slice(j0, j0 + len(ids))
                F[:, k] = np.stack([cur[s], cur[s + 1], cur[s + 1]], 2); ba[:, k] = np.stack([1 - ts, ts, 0 * ts], 2); nr[:, k] = nn
                to[:, k] = (nn * p).sum(2); w[:, k] = ok / np.maximum(self.noise[:, ids], self.sig) ** 2
                left.append(np.abs((nn * off[I, J, s]).sum(2))[ok]); good[:, part] = ok.sum(1) >= 5
            u, l = up[len(up) // 2], min(lo, key=lambda v: abs(float(m.v[v, 0] - m.v[up[len(up) // 2], 0]))); g = np.flatnonzero(good.all(1))
            if len(g) >= 4:
                # the opening the landmarks show, not the head's own: that one is held back by what an expression costs
                gap = (P[g, u] - P[g, l]).norm(dim=1).cpu().numpy(); way = X[u] - X[l]; far, who = [], []
                for i, G in zip(g, gap):
                    v = q[i, u] - q[i, l]; px = np.linalg.norm(v); full = G * float(fit.lf[i].exp() / C[i, u, 2])         # the gap in pixels seen square on
                    if px < 0.5 * full or px < 1: continue
                    v = v / px; mid = (q[i, u] + q[i, l]) / 2; h = []
                    for ids in (UPPER[e], LOWER[e]):
                        k = self.kp[i, ids]; k = k[(k[:, 2] > 0.5) & (self.noise[i, ids] < self.most), :2] - mid
                        h.append(np.median((k @ v)[np.argsort(np.abs(k @ np.array([-v[1], v[0]])))[:4]]))
                    far.append(G * max(h[0] - h[1], 0) / px); who.append(i)
                if len(far) >= 4:
                    open_ = float(np.quantile(far, self.open_at)); rest.append((int(u), int(l), way / way.norm(), open_))
                    # a lid on its way down says nothing about where it rests; the lower one hardly moves in a blink
                    shut = np.array(who)[np.array(far) < self.shut * open_]; w[shut, e * len(UPPER[0]):(e + 1) * len(UPPER[0])] = 0
        fit.rest = rest; self.left = np.concatenate(left)
        t = lambda x: torch.tensor(x, device=dev)
        return dict(F=t(F), ba=t(ba), n=t(nr), to=t(to), w=t(w), say=torch.full((N, M), float(self.weight), device=dev, dtype=torch.float64))


def together(*rows):
    """Several kinds of point equations in one table."""
    rows = [{"say": torch.ones_like(r["w"]), **r} for r in rows]
    return {k: torch.cat([r[k] for r in rows], 1) for k in rows[0]}
