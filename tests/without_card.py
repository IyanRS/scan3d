"""Runs a script or module of this project on the processor alone, for a look at a few pictures or a test while the graphics card is
busy or missing: whatever asks for the card gets the processor, and a small z-buffer renderer stands in for nvdiffrast's. Slow: fine for
single shots, not for whole stages.

    python tests/without_card.py tests/fine_term.py [ARGS]
    python tests/without_card.py -m scan3d.face.gnm [ARGS]
"""
import os
import runpy
import sys
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch                                                                           # noqa: E402


def as_cpu(f):
    """f, given the processor wherever it is asked for the card."""
    here = lambda v: torch.device("cpu") if isinstance(v, (str, torch.device)) and str(v).startswith("cuda") else v

    def g(*a, **k):
        return f(*[here(x) for x in a], **{n: here(v) for n, v in k.items()})
    return g


for _n in ("tensor", "as_tensor", "zeros", "ones", "full", "empty", "eye", "arange", "linspace", "rand", "randn", "randint", "randperm",
        "zeros_like", "ones_like", "full_like", "empty_like", "sparse_coo_tensor", "autocast"):
    setattr(torch, _n, as_cpu(getattr(torch, _n)))


class Generator(torch.Generator):
    def __new__(cls, device="cpu"):
        return super().__new__(cls, "cpu")


torch.Generator = Generator
torch.Tensor.to = as_cpu(torch.Tensor.to)
torch.Tensor.cuda = lambda self, *a, **k: self
torch.cuda.empty_cache = lambda: None


def rasterize(ctx, pos, tri, resolution, **k):
    """As nvdiffrast's: for every pixel the shares of the nearest face's first two corners, its depth, and its number from 1 on."""
    h, w = resolution
    out = torch.zeros(len(pos), h, w, 4)
    F = tri.long()
    for b in range(len(pos)):
        P = pos[b].double()
        iw = 1 / P[:, 3]
        x, y, z = (P[:, 0] * iw + 1) * w / 2 - .5, (P[:, 1] * iw + 1) * h / 2 - .5, P[:, 2] * iw
        X, Y = x[F], y[F]
        ok = (P[:, 3][F] > 0).all(1) & torch.isfinite(X).all(1) & torch.isfinite(Y).all(1)
        x0, x1 = X.amin(1).ceil().clamp(0, w), X.amax(1).floor().clamp(-1, w - 1)
        y0, y1 = Y.amin(1).ceil().clamp(0, h), Y.amax(1).floor().clamp(-1, h - 1)
        area = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
        nx, ny = (x1 - x0 + 1).clamp_min(0).nan_to_num(0).long(), (y1 - y0 + 1).clamp_min(0).nan_to_num(0).long()
        f = torch.nonzero(ok & (nx * ny > 0) & (area.abs() > 1e-12))[:, 0]
        best, who = torch.full((h * w,), float("inf"), dtype=torch.float64), torch.zeros(h * w, dtype=torch.long)
        su, sv = torch.zeros(h * w, dtype=torch.float64), torch.zeros(h * w, dtype=torch.float64)
        many = (nx * ny)[f]
        order = torch.argsort(many)
        f, many = f[order], many[order]
        end = torch.cumsum(many, 0)
        a = 0
        while a < len(f):                            # a few million candidate pixels at a time
            c = int(torch.searchsorted(end, (end[a - 1] if a else 0) + 4_000_000, right=True))
            c = max(c, a + 1)
            g, m = f[a:c], many[a:c]
            t = torch.repeat_interleave(g, m)
            at = torch.arange(len(t)) - torch.repeat_interleave(torch.cumsum(m, 0) - m, m)
            px, py = x0[t] + at % nx[t], y0[t] + torch.div(at, nx[t], rounding_mode="floor")
            A = lambda i, j: (X[t, i] - px) * (Y[t, j] - py) - (X[t, j] - px) * (Y[t, i] - py)
            u, v = A(1, 2) / area[t], A(2, 0) / area[t]
            r = 1 - u - v
            k_ = (u >= 0) & (v >= 0) & (r >= 0)
            t, u, v, r = t[k_], u[k_], v[k_], r[k_]
            q = py[k_].long() * w + px[k_].long()
            d = u * z[F[t, 0]] + v * z[F[t, 1]] + r * z[F[t, 2]]
            seen = (d >= -1) & (d <= 1)
            q, d, t, u, v, r = q[seen], d[seen], t[seen], u[seen], v[seen], r[seen]
            best.scatter_reduce_(0, q, d, "amin")
            n = d <= best[q]
            q, t, u, v, r = q[n], t[n], u[n], v[n], r[n]
            a_, b_, c_ = u * iw[F[t, 0]], v * iw[F[t, 1]], r * iw[F[t, 2]]          # shares in space, not in the picture
            s = a_ + b_ + c_
            su[q], sv[q], who[q] = a_ / s, b_ / s, t + 1
            a = c
        out[b] = torch.stack([su, sv, torch.where(who > 0, best, 0.), who.double()], 1).view(h, w, 4).float()
    return out, None


def interpolate(attr, rast, tri, **k):
    t = rast[..., 3].long() - 1
    on = t >= 0
    out = torch.zeros(*t.shape, attr.shape[-1], dtype=attr.dtype)
    b, y, x = torch.nonzero(on, as_tuple=True)
    f, u, v = tri.long()[t[on]], rast[..., 0][on].to(attr.dtype)[:, None], rast[..., 1][on].to(attr.dtype)[:, None]
    a = b if len(attr) > 1 else torch.zeros_like(b)
    out[b, y, x] = u * attr[a, f[:, 0]] + v * attr[a, f[:, 1]] + (1 - u - v) * attr[a, f[:, 2]]
    return out, None


def texture(tex, uv, filter_mode="linear", **k):
    """tex (1,H,W,C) at places uv (N,h,w,2), between the four pixels around each; repeats beyond its edges."""
    T = tex[0]
    H, W = T.shape[:2]
    x, y = uv[..., 0] * W - .5, uv[..., 1] * H - .5
    x0, y0 = x.floor(), y.floor()
    a, b = (x - x0)[..., None], (y - y0)[..., None]
    at = lambda i, j: T[j.long() % H, i.long() % W]
    return (at(x0, y0) * (1 - a) + at(x0 + 1, y0) * a) * (1 - b) + (at(x0, y0 + 1) * (1 - a) + at(x0 + 1, y0 + 1) * a) * b


_dr = types.ModuleType("nvdiffrast.torch")
_dr.rasterize, _dr.interpolate, _dr.texture = rasterize, interpolate, texture
_dr.RasterizeCudaContext = lambda *a, **k: None
_dr.antialias = lambda color, rast, pos, tri, **k: color
_p = types.ModuleType("nvdiffrast")
_p.torch = _dr
sys.modules["nvdiffrast"], sys.modules["nvdiffrast.torch"] = _p, _dr

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if sys.argv[1] == "-m":
        sys.argv = sys.argv[2:]
        runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
    else:
        sys.argv = sys.argv[1:]
        sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
        runpy.run_path(sys.argv[0], run_name="__main__")
