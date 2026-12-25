"""The mesh that is drawn: GNM's skin (see gnm.py) and the head model's eyeballs. The model's own triangles are up to 5 mm wide, and where
a brow comes down or a lid turns each is pressed together by its own amount: brows get kinks and lids show the mesh.

GNM's points sit on a smooth surface through every point of the model: each triangle split in four, twice (modified butterfly scheme), so
that all that is fitted stays as it is and what lies between bends evenly. Every point drawn is a fixed mixture of the model's points: one
sparse matrix, for places, movements or anything else on the points. In shots whose expression GNM found (moves.py) the points are where
that has them."""
from functools import lru_cache

import numpy as np
import torch
from scipy.sparse import coo_matrix, csr_matrix, identity, vstack
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .common import BALL, F0, SKIN, SKIN_END, V0

ROUNDS = 2
CLEAR = 1.5e-4                                       # m: skin stays at least this far off an eyeball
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
    """Faces F (m,3) over points V (n,3), each split in four: (4m,3) with the four of a face in a row, new points numbered from n on; and
    the matrix (new n, n) that gives all points. Where V is folded sharply, as in ears,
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
def split_model():
    """The model's skin and eyeballs split: fine faces (m,3), the face of the model each comes from (m,), where in it its corners are
    (m,3,3), and the matrix from the model's points to the fine ones."""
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
def laid():
    """What gnm.make found."""
    from .gnm import OUT
    if not OUT.exists():
        raise FileNotFoundError(f"Missing {OUT}: run `python -m scan3d.face.gnm` once")
    return dict(np.load(OUT))


@lru_cache(None)
def mesh():
    """Faces (m,3), GNM's skin first and then the eyeballs, which of them are eyeball (m,), and the matrix (n,5023) from the model's
    points to the drawn ones."""
    g, (F, src, _, W) = laid(), split_model()
    n = len(g["ids"])
    ball = F[(F0[src] >= SKIN_END).all(1)]
    used, ball = np.unique(ball, return_inverse=True)
    G = csr_matrix((g["G"], g["G_at"]), (n, len(SKIN)))
    ball = ball.reshape(-1, 3) + n
    return np.concatenate([g["faces"], ball]), np.arange(len(g["faces"]) + len(ball)) >= len(g["faces"]), vstack([G, W[used]]).tocsr()


def parts(name):
    """Which drawn points are on one of GNM's parts: "sock" (inside of the mouth), "socket" (behind the lids), or 1, 2 on its lips."""
    v = laid()[name]
    return np.r_[v, np.zeros(mesh()[2].shape[0] - len(v), v.dtype)]


@lru_cache(None)
def skin():
    """The faces of the skin alone and their numbers into uvs, on the graphics card, and those places."""
    (F, eye, _), (u, k) = mesh(), uvs()
    to = lambda v, t: torch.tensor(v, dtype=t, device="cuda").contiguous()
    return to(F[~eye], torch.int32), to(k[~eye], torch.int32), to(u, torch.float32)


@lru_cache(None)
def mouth_faces(wide=3.5e-3):
    """Which faces of the skin one sees through open lips: all that face into the mouth, and of those the ones behind the lips."""
    F, sock, lips, Y = skin()[0].cpu().numpy(), parts("sock") > 0, parts("lips") > 0, rest(V0)
    into = sock | (lips & (cKDTree(Y[sock]).query(Y)[0] < wide))
    return into[F].all(1), sock[F].any(1)


@lru_cache(None)
def on_gpu(dtype=torch.float32):
    W = mesh()[2].tocoo()
    return torch.sparse_coo_tensor(torch.tensor(np.stack([W.row, W.col]).astype(np.int64)), torch.tensor(W.data, dtype=dtype), W.shape,
        device="cuda", check_invariants=False).coalesce()


def points(V):
    """Whatever the model's points have, V (5023,k), on the drawn ones (n,k); numpy or torch. For places use rest or posed."""
    return on_gpu(V.dtype) @ V if torch.is_tensor(V) else mesh()[2] @ V


@lru_cache(None)
def beside():
    """How far (n,3) the drawn points lie off those mixtures, as nostrils and the inside of the mouth do."""
    g, G = laid(), mesh()[2]
    o = np.zeros((G.shape[0], 3))
    o[:len(g["rest"])] = g["rest"] - (G @ V0)[:len(g["rest"])]
    return o


def rest(X):
    """The drawn points (n,3) of the resting head X (5023,3), numpy or torch."""
    o = beside()
    return points(X) + (torch.tensor(o, dtype=X.dtype, device="cuda") if torch.is_tensor(X) else o)


def posed(s, i, P):
    """The drawn points (n,3) of shot i of state s, the model's points being at P (5023,3, numpy): where GNM has them, if it was asked,
    and moved as P is against the head it left."""
    base, at = (rest(s.X), s.X) if s.V is None else (s.V[i].astype(float), s.P[i])
    V = base + mesh()[2] @ (P - at)
    n = len(laid()["ids"])
    for e, (a, b) in BALL.items():
        c = P[a:b].mean(0)
        r = np.linalg.norm(P[a:b] - c, axis=1).mean()
        d = np.linalg.norm(V[:n] - c, axis=1)
        k = np.flatnonzero(d < r + CLEAR)            # no lid cuts into an eyeball
        V[k] = c + (V[k] - c) * ((r + CLEAR) / d[k])[:, None]
        k, edge, into = behind_lids(e)               # and from its edge it goes straight back to the eyeball
        q = V[edge] - c
        z = q[:, :2] * np.minimum(1, .96 * r / (np.linalg.norm(q[:, :2], axis=1) + 1e-12))[:, None]
        z = np.c_[z, np.minimum(np.sqrt((.97 * r) ** 2 - (z ** 2).sum(1)), q[:, 2])]
        V[k] = c + q + (z - q) * into[:, None]
    k, edge, into = behind_lips()                    # the lining of the mouth stays inside and behind the lips, however far they open
    c, w = V[np.unique(edge)].mean(0), into[:, None]
    V[k, :2] = c[:2] + (V[k, :2] - c[:2]) * (1 - .25 * w)
    V[k, 2] = np.minimum(V[k, 2], V[edge, 2] - .004 * into)
    return V


def lining(inside, rim):
    """The skin points inside (n,), the point on the edge of that part that each lies behind (the nearest along the skin), and how far
    behind it is: 0 at the edge to 1 at rim (m) and beyond."""
    F, n = laid()["faces"], len(inside)
    Y = rest(V0)[:n]
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    E = E[inside[E].any(1)]
    edge = np.setdiff1d(E, np.flatnonzero(inside))
    way = csr_matrix((np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=1), E.T), (n, n))
    d, _, at = dijkstra(way, directed=False, indices=edge, return_predecessors=True, min_only=True)
    k = np.flatnonzero(inside & np.isfinite(d))
    return k, at[k], (d[k] / rim).clip(0, 1)


@lru_cache(None)
def behind_lids(e):
    """lining of the socket of eye e. From .8 mm behind the edge of the lids on it is never seen."""
    n = len(laid()["ids"])
    inside = parts("socket")[:n] > 0
    return lining(inside & (np.linalg.norm(rest(V0)[:n] - V0[slice(*BALL[e])].mean(0), axis=1) < .03), 8e-4)


@lru_cache(None)
def behind_lips():
    """lining of the mouth."""
    return lining(parts("sock")[:len(laid()["ids"])] > 0, 6e-3)


def outside(X):
    """The drawn points as rest has them, numpy, but for the lining of the lids: that is where the edge is that it lies behind. So
    whatever goes by the distance from a lid's edge takes the thickness of the lid for the edge itself."""
    Y = rest(X).copy()
    for e in BALL:
        k, edge, _ = behind_lids(e)
        Y[k] = Y[edge]
    return Y


def on_ball(e):
    """Which of the drawn eyeball points are eye e's."""
    return np.asarray(mesh()[2][len(laid()["ids"]):][:, slice(*BALL[e])].sum(1))[:, 0] > .5


def back(V, X):
    """The model's points (5023,3) as skin and eyeballs V (n,3) carry them, X being the resting head."""
    g = laid()
    d = V - rest(X)
    B = csr_matrix((g["B"], g["B_at"]), (SKIN_END, len(g["ids"])))
    out = X.copy()
    out[:SKIN_END] += B @ d[:len(g["ids"])]
    for e, (a, b) in BALL.items():
        out[a:b] += d[len(g["ids"]):][on_ball(e)].mean(0)
    return out


@lru_cache(None)
def uvs():
    """Places on the skin map of the faces' corners: (k,2) and the faces' numbers into them (m,3). GNM's own layout; eyeballs have none."""
    g, eye = laid(), mesh()[1]
    return g["uvs"], np.concatenate([g["uv_faces"], np.zeros((eye.sum(), 3), int)])
