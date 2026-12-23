"""A finer skin over the head model's points. Its triangles are up to 5 mm wide, and where a brow comes down or a lid turns each is pressed
together by its own amount: brows get kinks and lids show the mesh. Here every triangle is split in four, twice, on a smooth surface that
still goes through every point of the model (modified butterfly scheme), so that all that is fitted stays as it is and what lies between
bends evenly. New points are fixed mixtures of old ones: one sparse matrix, for places, normals or anything else on the points."""
from functools import lru_cache

import numpy as np
import torch
from scipy.sparse import coo_matrix, identity

from .common import F0, SKIN, SKIN_END, V0

ROUNDS = 2
FLAT = .3, .8                                        # cosine of the angle between two faces: a fold, and smooth


def around(n):
    """Weights of the points round one with n of them, for the middle of the edge to the first; the point itself has 3/4."""
    if n == 3:
        return np.array([5, -1, -1]) / 12
    if n == 4:
        return np.array([3, 0, -1, 0]) / 8
    a = 2 * np.pi * np.arange(n) / n
    return (.25 + np.cos(a) + .5 * np.cos(2 * a)) / n


def split(F, V):
    """Faces F (m,3) over points V (n,3), each split in four: (4m,3) with the four of a face in a row, new points numbered from n on; and the
    matrix (new n, n) that gives all points. Where V is folded sharply, as in ears,
    edges stay straight: a smooth surface would cross itself."""
    n, third = len(V), {}
    nxt, of = [{} for _ in range(n)], {}
    up = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    up /= np.linalg.norm(up, axis=1, keepdims=True) + 1e-20
    for j, f in enumerate(F.tolist()):
        for k in range(3):
            a, b, c = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
            third[a, b], of[a, b] = c, j             # the point across from each directed edge, and its face
            nxt[a][b] = c                            # and the next one round each point
    rim = {}
    for a, b in third:
        if (b, a) not in third:
            rim.setdefault(a, []).append(b)
            rim.setdefault(b, []).append(a)

    def ring(a, b):
        """Points round a from b on, None if a is on a rim."""
        r, q = [b], nxt[a].get(b)
        while q is not None and q != b and len(r) < 40:
            r.append(q)
            q = nxt[a].get(q)
        return r if q == b else None

    def inner(a, b):
        """What a says about the middle of the edge to b, if it has other than six neighbours; 0 if it has six, None on a rim."""
        r = ring(a, b)
        if r is None or len(r) == 6:
            return None if r is None else 0
        return [(a, .75)] + list(zip(r, around(len(r))))

    def middle(a, b):
        if (a, b) not in third or (b, a) not in third:                           # along a rim, by the rim alone
            o = [next((x for x in rim[p] if x != q), None) if len(rim[p]) == 2 else None for p, q in ((a, b), (b, a))]
            if None in o:
                return [(a, .5), (b, .5)]
            return [(a, 9 / 16), (b, 9 / 16), (o[0], -1 / 16), (o[1], -1 / 16)]
        bend = np.interp(up[of[a, b]] @ up[of[b, a]], FLAT, [0, 1])
        return [(a, (1 - bend) / 2), (b, (1 - bend) / 2)] + [(p, w * bend) for p, w in smooth(a, b)]

    def smooth(a, b):
        s = [inner(a, b), inner(b, a)]
        odd = [x for x in s if x]
        if odd:
            return [(p, w / len(odd)) for x in odd for p, w in x]
        c, d = third[a, b], third[b, a]
        out = [(a, .5), (b, .5), (c, .125), (d, .125)]
        for p, q, far in ((a, c, b), (c, b, a), (d, a, b), (b, d, a)):
            w = third.get((p, q)) if (q, p) in third and third[q, p] == far else third.get((q, p))
            out += [(w, -1 / 16)] if w is not None else [(p, -1 / 16), (q, -1 / 16), (far, 1 / 16)]       # none there: as if mirrored
        return out
    new, rows = {}, []
    G = np.zeros((len(F), 4, 3), int)
    for j, f in enumerate(F.tolist()):
        m = []
        for k in range(3):
            a, b = f[k], f[(k + 1) % 3]
            e = (min(a, b), max(a, b))
            if e not in new:
                new[e] = n + len(new)
                rows += [(new[e], p, w) for p, w in middle(*e)]
            m.append(new[e])
        G[j] = [f[0], m[0], m[2]], [m[0], f[1], m[1]], [m[2], m[1], f[2]], m
    r, c, w = zip(*rows)
    top = identity(n, format="coo")
    W = coo_matrix((np.r_[top.data, w], (np.r_[top.row, r], np.r_[top.col, c])), (n + len(new), n))
    return G.reshape(-1, 3), W.tocsr()


@lru_cache(None)
def mesh():
    """Of the head's skin and eyeballs: fine faces (m,3), the face of the model each comes from (m,), where in it its corners are (m,3,3),
    and the matrix from the model's points to the fine ones."""
    src = np.flatnonzero(SKIN[F0].all(1) | (F0 >= SKIN_END).all(1))
    F, W = F0[src], identity(len(SKIN), format="csr")
    at = np.tile(np.eye(3), (len(F), 1, 1))
    for _ in range(ROUNDS):
        F, w = split(F, W @ V0)
        W = w @ W
        a, b, c = at[:, 0], at[:, 1], at[:, 2]
        p, q, r = (a + b) / 2, (b + c) / 2, (c + a) / 2
        at = np.stack([np.stack(t, 1) for t in ((a, p, r), (p, b, q), (r, q, c), (p, q, r))], 1).reshape(-1, 3, 3)
        src = np.repeat(src, 4)
    return F, src, at, W


@lru_cache(None)
def skin():
    """The fine faces of the skin alone and their numbers into uvs, on the graphics card, and those places."""
    (F, src, _, _), (u, k) = mesh(), uvs()
    j = SKIN[F0[src]].all(1)
    to = lambda v, t: torch.tensor(v, dtype=t, device="cuda").contiguous()
    return to(F[j], torch.int32), to(k[j], torch.int32), to(u, torch.float32)


@lru_cache(None)
def on_gpu(dtype=torch.float32):
    W = mesh()[3].tocoo()
    return torch.sparse_coo_tensor(torch.tensor(np.stack([W.row, W.col]).astype(np.int64)), torch.tensor(W.data, dtype=dtype), W.shape,
        device="cuda", check_invariants=False).coalesce()


def points(V):
    """Whatever the model's points have, V (5023,k), on the fine ones (n,k); numpy or torch. Given fine ones, just those."""
    if len(V) != len(SKIN):
        return V
    return on_gpu(V.dtype) @ V if torch.is_tensor(V) else mesh()[3] @ V


@lru_cache(None)
def uvs():
    """Places on the skin map of the fine faces' corners: (k,2) and the faces' numbers into them (m,3)."""
    from .common import MP
    z = np.load(MP)
    F, src, at, _ = mesh()
    q = (z["uvs"][z["uv_faces"][src]][:, None] * at[..., None]).sum(2)            # (m,3,2)
    u, k = np.unique(q.reshape(-1, 2).round(9), axis=0, return_inverse=True)
    return u, k.reshape(-1, 3)
