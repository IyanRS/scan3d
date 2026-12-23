"""Light that the head itself can block: many directions around the head, each with its own colour and strength, that reach a point
of the skin only if nothing of the head is in the way. The strengths come from a photo whose skin colour is known."""
import numpy as np
import nvdiffrast.torch as dr
import torch

from .common import cu, gl
from .lips import throat, throat_faces

COUNT, WRAP = 128, .4                                # directions; how far light creeps round the edge of a shadow, as skin lets it
BIAS, SOFT = .0025, .003                             # m: how far off its own surface a point looks, half width of a shadow's edge
TAPS = [(0, 0)] + [(np.cos(a) * r, np.sin(a) * r) for r, k in ((.5, 5), (1, 8)) for a in np.arange(k) * 2 * np.pi / k + r]


def sphere(n=COUNT):
    """n directions spread evenly."""
    i = np.arange(n) + .5
    z, a = 1 - 2 * i / n, np.pi * (1 + 5 ** .5) * i
    r = np.sqrt(1 - z * z)
    return cu(np.stack([r * np.cos(a), r * np.sin(a), z], 1))


def smoother(D):
    """Each direction less the mean of its neighbours: large where a light differs from those around it."""
    w = torch.exp((D @ D.T - 1) / (1.5 ** 2 * 4 * np.pi / len(D)))
    w.fill_diagonal_(0)
    return torch.eye(len(D), device=D.device) - w / w.sum(1, keepdim=True)


class Blockers:
    """What the head P (V,3), faces F (int32), hides from each direction D (K,3)."""

    def __init__(self, P, F, D, size=256):
        # the head is hollow: a sheet behind the lips keeps light that enters at the neck out of the mouth
        F = torch.cat([F, torch.tensor(throat_faces(len(P)), dtype=torch.int32, device=F.device)]).contiguous()
        P = torch.cat([P, throat(P[None])[0].to(P.dtype)])
        up = torch.where(D[:, 1:2].abs() < .9, cu([0, 1., 0])[None], cu([1., 0, 0])[None])
        a = torch.nn.functional.normalize(torch.linalg.cross(up, D), dim=1)
        self.D, self.B = D, torch.stack([a, torch.linalg.cross(D, a), D], 1)
        self.c = (P.amax(0) + P.amin(0)) / 2
        self.h = (P - self.c).norm(dim=1).max() * 1.02
        Z = []
        for k in range(0, len(D), 32):
            q = torch.einsum("kij,vj->kvi", self.B[k:k + 32], P - self.c) / self.h
            v = torch.stack([q[..., 0], q[..., 1], -q[..., 2] * .9, torch.ones_like(q[..., 0])], 2).contiguous()
            r, _ = dr.rasterize(gl(), v, F, (size, size))
            z, _ = dr.interpolate(q[..., 2:].contiguous(), r, F)
            Z.append(torch.where(r[..., 3:] > 0, z, torch.full_like(z, -9.)).permute(0, 3, 1, 2))
        self.Z = torch.cat(Z)

    def open(self, X, n, pick=slice(None)):
        """How much of the way to each direction is free from points X (m,3) with normals n (m,3): (K,m)."""
        B, Z = self.B[pick], self.Z[pick]
        q = torch.einsum("kij,mj->kmi", B, X + n * BIAS - self.c) / self.h
        o = 0
        for dx, dy in TAPS:
            g = q[..., :2] + cu([dx, dy]) * SOFT / self.h
            z = torch.nn.functional.grid_sample(Z, g[:, :, None], mode="nearest", align_corners=False,
                padding_mode="border")[:, 0, :, 0]
            o = o + ((q[..., 2] - z) * self.h > -BIAS).float() / len(TAPS)
        return o

    def reach(self, X, n, pick=slice(None), o=None):
        """How much of each direction's light arrives at points X (m,3) with normals n (m,3): (m,K). o: from open, if known."""
        o = self.open(X, n, pick) if o is None else o
        return (o * (self.D[pick] @ n.T + WRAP).clamp_min(0) / (1 + WRAP)).T

    def shade(self, X, n, x, chunk=120000):
        """Log light arriving at X from lights x (K,3): (m,3). Lights that are off cost nothing."""
        on = torch.nonzero(x.amax(1) > 1e-3 * x.max())[:, 0]
        return torch.cat([self.reach(a, b, on) @ x[on] for a, b in zip(X.split(chunk), n.split(chunk))]).clamp_min(1e-3).log()


def solve(T, y, w, smooth, x=None, rounds=5, rough=.002, small=.002, robust=.6, steps=60):
    """Lights x (N,K,3), none negative, of N photos at once. T (N,m,K) from reach, y (N,m,3) log light arriving (photo less skin
    colour), w (N,m) how much a point counts, smooth from smoother. Relative misses count; big ones count less."""
    n = T.shape[2]
    keep = rough * .1 * n * smooth.T @ smooth + small * torch.eye(n, device=T.device)
    yl = y.exp()
    x = torch.full((len(T), n, 3), .05, device=T.device) if x is None else x
    for _ in range(rounds):
        p = (T @ x).clamp_min(1e-3)
        e = (y - p.log()).pow(2).mean(2).sqrt()
        Tw = T * (w / (1 + (e / robust) ** 2) / p.mean(2).clamp_min(.03) ** 2)[..., None]
        G = Tw.transpose(1, 2) @ T
        G = G + torch.diagonal(G, dim1=1, dim2=2).mean(1)[:, None, None] * keep
        b = Tw.transpose(1, 2) @ yl
        s = 1 / G.abs().sum(2).amax(1).clamp_min(1e-9)[:, None, None]
        z, t = x, 1.
        for _ in range(steps):                       # accelerated projected gradient
            x1 = (z - s * (G @ z - b)).clamp_min(0)
            t1 = (1 + (1 + 4 * t * t) ** .5) / 2
            z = x1 + (t - 1) / t1 * (x1 - x)
            x, t = x1, t1
    return x
