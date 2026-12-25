"""The mesh the head is drawn on: GNM Head (github.com/google/GNM, Apache 2.0), 12,000 points of skin where the head model has 3,900, with
inner lids, nostrils and the inside of the mouth. The shape stays the one solved from the videos: GNM's skin is laid on the head model's
once (make), every point then a fixed mixture of the model's points, so it takes on any head. Expressions come from GNM's own fit, see
moves.py; the head model's points ride along, for all that is measured on them.

    python -m scan3d.face.gnm          # once
"""
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..paths import MODELS
from .common import BALL, CURVE, F0, LOOP, MP, SKIN, SKIN_END, V0

CACHE = MODELS / "gnm" / "cache"                     # where GNM's own loader keeps its files
FILE = CACHE / "v4_0" / "gnm_head.npz"
OUT = MODELS / "gnm" / "face_gnm.npz"
HEAD = 1                                             # joints: neck, head, eyes
# points of GNM along the lid edges, corner to corner (upper, lower), and at the corners of the mouth: its 68 sparse landmarks
LIDS = {"R": ((7426, 7288, 7404, 11027), (7426, 7307, 6739, 11027)), "L": ((1298, 1160, 1276, 4899), (1298, 1179, 611, 4899))}
MOUTH, INNER = (10653, 4525), (12285, 12271)


@lru_cache(None)
def model():
    if not FILE.exists():
        raise FileNotFoundError(f"Missing {FILE}: see 'Face' in the README for how to get GNM")
    z = np.load(FILE)
    m = {k: z[k] for k in z.files if not k.startswith(("quad", "mirror", "version", "variant"))}
    m["group"] = {str(n): w > .5 for n, w in zip(m.pop("vertex_group_names"), m.pop("vertex_groups"))}
    return m


def sim(a, b, scale=True):
    """Size, turn and shift that bring points a onto b."""
    ma, mb = a.mean(0), b.mean(0)
    U, S, Vt = np.linalg.svd((b - mb).T @ (a - ma))
    d = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U * d @ Vt
    s = (S * d).sum() / ((a - ma) ** 2).sum() if scale else 1.
    return s, R, mb - s * R @ ma


def ball(P):
    """Middle and radius of the ball that points P lie on."""
    x = np.linalg.lstsq(np.c_[2 * P, np.ones(len(P))], (P ** 2).sum(1), rcond=None)[0]
    return x[:3], np.sqrt(x[3] + x[:3] @ x[:3])


def normals(V, F):
    n, f = np.zeros_like(V), np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], f)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)


def near(P, V, F, n=None, ok=None, k=24):
    """The triangle of mesh V, F nearest to each point: its number, the shares of its corners, and how far it is. n: normals that must
    roughly agree; ok(i, f): which pairs are allowed at all."""
    j = cKDTree(V[F].mean(1)).query(P, k=k)[1]
    a, u, v = V[F[j, 0]], V[F[j, 1]] - V[F[j, 0]], V[F[j, 2]] - V[F[j, 0]]
    q = P[:, None] - a
    d = lambda x, y: (x * y).sum(-1)
    uu, uv, vv, qu, qv = d(u, u), d(u, v), d(v, v), d(q, u), d(q, v)
    D = uu * vv - uv ** 2 + 1e-30
    s, t = (vv * qu - uv * qv) / D, (uu * qv - uv * qu) / D
    e1, e2 = np.clip(qu / (uu + 1e-30), 0, 1), np.clip(qv / (vv + 1e-30), 0, 1)
    e3 = np.clip(d(q - u, v - u) / (d(v - u, v - u) + 1e-30), 0, 1)
    # the foot of the point inside the triangle, else on the nearest of its edges
    c = np.stack([np.stack([s, t], -1), np.stack([e1, 0 * e1], -1), np.stack([0 * e2, e2], -1), np.stack([1 - e3, e3], -1)], 2)
    r = np.linalg.norm(q[:, :, None] - c[..., :1] * u[:, :, None] - c[..., 1:] * v[:, :, None], axis=-1)
    r[..., 0] = np.where((s < 0) | (t < 0) | (s + t > 1), 9, r[..., 0])
    h, r = r.argmin(-1), r.min(-1)
    if n is not None:
        fn = np.cross(u, v)
        r = r + np.where(d(fn, n[:, None]) < .3 * np.linalg.norm(fn, axis=-1), .05, 0)
    if ok is not None:
        r = r + np.where(ok(np.arange(len(P))[:, None], j), 0, .05)
    m, i = r.argmin(1), np.arange(len(P))
    st = c[i, m, h[i, m]]
    return j[i, m], np.c_[1 - st.sum(1), st], r[i, m]


def edges(F, n):
    """One row per edge of the mesh, +1 and -1 at its ends."""
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    k = np.arange(len(e))
    return e, sp.csr_matrix((np.r_[np.ones(len(e)), -np.ones(len(e))], (np.r_[k, k], e.T.ravel())), (len(e), n))


def pose(expression, rotations, translation, rest, joints):
    """GNM's posed points (V,3), and the turn and shift of its head joint, for a person's resting mesh and its joints."""
    m = model()
    V = rest + np.tensordot(expression, m["expression_basis"], 1)
    R = Rotation.from_rotvec(rotations).as_matrix()
    V = V + ((R - np.eye(3)).reshape(-1) @ m["pose_correctives_regressor"]).reshape(-1, 3)
    A, t = [], []                                    # of every joint: x -> A x + t
    for j, up in enumerate(m["joint_parent_indices"]):
        a = R[j] if up < 0 else A[up] @ R[j]
        at = joints[j] + translation if up < 0 else A[up] @ joints[j] + t[up]
        A.append(a)
        t.append(at - a @ joints[j])
    w = m["skinning_weights"]
    return np.einsum("jv,jab,vb->va", w, np.stack(A), V) + w.T @ np.stack(t), (A[HEAD], t[HEAD])


def wear(X):
    """GNM's whole mesh on a person's resting head X (5023,3), its joints, and the turn and shift that stand both upright as GNM
    has them."""
    from .fine import laid, rest
    m, ids = model(), laid()["ids"]
    g, T, n = m["group"], m["template_vertex_positions"].astype(float), len(ids)
    s, R, t = sim(T[ids], rest(X)[:n])
    Y = s * T @ R.T + t
    D, near_, on = rest(X)[:n] - Y[ids], cKDTree(T[ids]), np.zeros(len(T), bool)
    on[ids] = True
    d, j = near_.query(T[~on], k=8)                  # neck and shoulders: as the skin nearest to them
    w = 1 / (d + 1e-4)
    Y[~on] += (D[j] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
    Y[ids] = rest(X)[:n]
    joints = s * m["template_joint_positions"] @ R.T + t
    for i, (k, e) in enumerate((("left_eye", "L"), ("right_eye", "R"))):          # eyeballs in the place and size of ours
        P = X[slice(*BALL[e])]
        c, r = ball(P[np.linalg.norm(P - P.mean(0), axis=1) < .0135])
        c0, r0 = ball(T[g[k] & g["scleras"]])
        Y[g[k]] = (T[g[k]] - c0) @ R.T * (r / r0) + c
        joints[2 + i] = c
    lips = ids[np.linalg.norm(T[ids] - T[list(INNER)].mean(0), axis=1) < .04]
    a, B, b = sim(T[lips], Y[lips])
    inside = g["teeth"] | g["gums"] | g["tongue"]
    Y[inside] = a * T[inside] @ B.T + b
    _, R, t = sim(Y[ids], T[ids], scale=False)
    return Y, joints, (R, t)


def lid_edge():
    """GNM's points along every lid edge, and the place on the head model's lid edge that each belongs to."""
    m = model()
    V, g = m["template_vertex_positions"].astype(float), m["group"]["skin_exterior"]
    F = m["triangles"]
    e, _ = edges(F[g[F].all(1)], len(V))
    G = sp.csr_matrix((np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), e.T), (len(V),) * 2)

    def way(a, z):
        pre = dijkstra(G, directed=False, indices=a, return_predecessors=True)[1]
        r = [z]
        while r[-1] != a:
            r.append(pre[r[-1]])
        return r[::-1]
    ids, to = [], []
    for k in "LR":
        u, d = (V0[list(c)][np.argsort(V0[list(c)][:, 0])] for c in CURVE[k])
        c0, c1 = (u[0] + d[0]) / 2, (u[-1] + d[-1]) / 2
        w = (c1 - c0) / np.linalg.norm(c1 - c0) * .0015
        for main, q in zip(LIDS[k], (u, d)):
            r = [main[0]] + [x for a, z in zip(main[:-1], main[1:]) for x in way(a, z)[1:]]
            r = r[::-1] if V[r[0], 0] > V[r[-1], 0] else r
            along = lambda P: (lambda h: np.r_[0, h] / h[-1])(np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
            Q = np.vstack([c0 - w, q, c1 + w])
            ids += r
            to += list(np.stack([np.interp(along(V[r]), along(Q), Q[:, i]) for i in range(3)], 1))
    ids, k = np.unique(ids, return_index=True)
    return ids, np.array(to)[k]


def lay(log=print):
    """GNM's mesh on the head model's average head: first with GNM's own settings for shape, so that likely differences are bridged by
    likely shapes, then freely, bending less and less stiffly. Points (V,3) and which lie on the model's skin."""
    m = model()
    g, F = m["group"], m["triangles"]
    G = m["template_vertex_positions"].astype(float)
    own = np.array([not str(n).startswith("teeth") for n in m["identity_names"]])
    B = m["vertex_identity_basis"][own].astype(float)
    skin = np.flatnonzero(g["skin_exterior"] & ~g["mouth_sock"] & ~g["eye_sockets"])
    on = np.isin(np.arange(len(G)), skin)
    FS = F0[(F0 < SKIN_END).all(1)]
    jaw = np.load(MP)["jaw_weight"] > .5
    low = jaw[FS].mean(1) > .5
    bottom = V0[:SKIN_END, 1].min()
    L = V0[LOOP]
    corner = np.stack([L[L[:, 0].argmin()], L[L[:, 0].argmax()]])
    tip = lambda V, k: (lambda q: q[q[:, 2].argmax()])(V[k & (np.abs(V[:, 0]) < .01)])
    a = np.stack([ball(G[g[e]])[0] for e in ("left_eye", "right_eye")] + [tip(G, on)])
    b = np.stack([ball(V0[slice(*BALL[e])])[0] for e in "LR"] + [tip(V0, SKIN)])
    s, R, t = sim(a, b)
    X = s * G @ R.T + t
    B = s * B @ R.T
    co, (ri, rt) = np.zeros(len(B)), lid_edge()
    _, E = edges(F[on[F].any(1)], len(G))
    LE = E.T @ E
    lipu, lipl = g["upper_lip"][skin], g["lower_lip"][skin]
    ok = lambda i, f: ~((lipu[i] & low[f]) | (lipl[i] & ~low[f]))      # a lip never goes to the other one
    cross = lambda p: -np.stack([np.stack([0 * p[:, 0], -p[:, 2], p[:, 1]], 1), np.stack([p[:, 2], 0 * p[:, 0], -p[:, 0]], 1),
        np.stack([-p[:, 1], p[:, 0], 0 * p[:, 0]], 1)], 1)
    fn = normals_of(V0, FS)
    for it in range(60):
        f, w, d = near(X[skin], V0, FS, normals(X, F)[skin], ok)
        T = (V0[FS[f]] * w[..., None]).sum(1)
        good = (d < np.interp(it, [0, 20, 60], [.02, .008, .003])) & (T[:, 1] > bottom + .012)
        if it < 20:
            n, q = fn[f], X[skin]
            J = [np.c_[np.cross(q, n), n, np.einsum("bmk,mk->mb", B[:, skin], n)] * good[:, None]]
            r = [((T - q) * n).sum(1) * good]
            for ids, to, k in ((ri, rt, 2.), (np.array(MOUTH), corner[np.argsort(X[list(MOUTH), 0]).argsort()] + [0, 0, .004], 8.)):
                J.append(k * np.concatenate([cross(X[ids]), np.tile(np.eye(3), (len(ids), 1, 1)), B[:, ids].transpose(1, 2, 0)],
                    2).reshape(3 * len(ids), -1))
                r.append(k * (to - X[ids]).ravel())
            J, r = np.vstack(J), np.concatenate(r)
            H, v, k = J.T @ J, J.T @ r, 2e-2 * np.interp(it, [0, 20], [3, .4])
            H[np.arange(6, len(H)), np.arange(6, len(H))] += k
            v[6:] -= k * co
            x = np.linalg.solve(H, v)
            co += x[6:]
            R = Rotation.from_rotvec(x[:3]).as_matrix()
            X, B = (X - np.tensordot(co - x[6:], B, 1)) @ R.T + x[3:6], B @ R.T
            X = X + np.tensordot(co, B, 1)
            start = X
        else:
            k, D = np.zeros(len(G)), np.zeros_like(G)
            k[skin], D[skin] = good, T - start[skin]
            k[ri], D[ri] = 30, rt - start[ri]
            X = start + splu(sp.csc_matrix(np.interp(it, [20, 60], [30, .8]) * LE + sp.diags(k + 1e-9))).solve(k[:, None] * D)
    f, w, d = near(X[skin], V0, FS, normals(X, F)[skin], ok)
    lies = np.zeros(len(G), bool)
    lies[skin] = (d < .003) & (X[skin, 1] > bottom + .004)
    log(f"GNM's skin laid on the head model: {lies[skin].mean():.0%} of it, typically {np.median(d[lies[skin]]) * 1e3:.3f} mm off")
    return X, lies


def normals_of(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)


def rim_of(F, V):
    """Which points (n,) lie on the longest open edge of the mesh."""
    e, k = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0, return_counts=True)
    e = e[k == 1]
    piece = connected_components(sp.csr_matrix((np.ones(len(e)), e.T), (len(V),) * 2), directed=False)[1]
    long = np.bincount(piece[e[:, 0]], np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1))
    on = np.zeros(len(V), bool)
    on[e.ravel()] = piece[e.ravel()] == long.argmax()
    return on


def make(out=OUT, log=print):
    """face_gnm.npz: which points and faces of GNM are drawn, how each follows the head model's points, and the way back."""
    from .fine import split_model
    m = model()
    g, F, n = m["group"], m["triangles"], len(m["template_vertex_positions"])
    X, lies = lay(log)
    # each point that lies on the skin goes with the smooth surface through the model's points, there and not on its flat triangles
    Ff, src, _, W = split_model()
    k = (F0[src] < SKIN_END).all(1)
    Ff, src = Ff[k], src[k]
    S, i = W @ V0, np.flatnonzero(lies)
    cut = near(X[i], S, Ff, k=8)[2] > .009           # neck and shoulders: the model has them, but they are not drawn
    neck, i = i[cut], i[~cut]
    jaw = np.load(MP)["jaw_weight"] > .5
    low = jaw[F0[src]].mean(1) > .5
    lipu, lipl = g["upper_lip"][i], g["lower_lip"][i]
    f, w, d = near(X[i], S, Ff, normals(X, F)[i], lambda a, b: ~((lipu[a] & low[b]) | (lipl[a] & ~low[b])))
    r = np.repeat(np.arange(len(i)), 3)
    A = sp.csr_matrix((w.ravel(), (r, Ff[f].ravel())), (len(i), len(S))) @ W
    off = X[i] - A @ V0
    size = np.linalg.norm(off, axis=1, keepdims=True)
    off *= ((size - 3e-4) / 5e-4).clip(0, 1)         # less than that is only the difference between flat and smooth
    past = np.zeros(n, bool)                         # what lies past the rim of the drawn neck comes back onto it: an even edge
    past[i] = (d > 1e-5) & (rim_of(Ff, S)[Ff[f]] | (w < 1e-6)).all(1)
    off[past[i]] = 0
    # the others (nostrils, inside of lids and mouth) go with those as a sheet of rubber would
    skin = g["skin"].copy()
    skin[neck] = False
    f_ = F[skin[F].all(1)]
    _, E = edges(f_, n)
    piece = connected_components(E.T @ E, directed=False)[1]
    skin &= np.bincount(piece[i], minlength=piece.max() + 1)[piece] > 500          # no scraps beside the cut
    f_ = F[skin[F].all(1)]
    _, E = edges(f_, n)
    i_ok = skin[i]
    A, off, i = A[i_ok], off[i_ok], i[i_ok]
    K, rest = (E.T @ E).tocsr(), np.flatnonzero(skin & ~np.isin(np.arange(n), i))
    solve = splu(sp.csc_matrix(K[rest][:, rest] + 1e-9 * sp.identity(len(rest))))
    Y = X.copy()
    Y[i] = A @ V0 + off
    Y[rest] += solve.solve(-(K[rest][:, i] @ (Y[i] - X[i])))
    far = solve.solve(-(K[rest][:, i] @ A).toarray())
    far /= far.sum(1, keepdims=True)
    far[np.abs(far) < 2e-4] = 0
    order = np.argsort(np.r_[i, rest])
    G = sp.vstack([A, sp.csr_matrix(far / far.sum(1, keepdims=True))]).tocsr()[order]
    ids = np.sort(np.r_[i, rest])
    keep = skin[F].all(1) & ~past[F].all(1)
    used = np.isin(ids, F[keep])
    G, ids = G[used], ids[used]
    new = np.full(n, -1)
    new[ids] = np.arange(len(ids))
    faces = new[F[keep]]
    uv, corner = np.unique(m["triangle_uvs"][keep].reshape(-1, 2).astype(float).round(7), axis=0, return_inverse=True)
    uv[:, 1] = 1 - uv[:, 1]
    # and back: every point of the head model on GNM's skin
    fb = F[keep & g["skin_exterior"][F].all(1)]
    v = np.arange(SKIN_END)
    lu, ll = g["upper_lip"][fb].all(1), g["lower_lip"][fb].all(1)
    f, w, d = near(V0[v], Y, fb, normals(V0, F0)[v], lambda a, b: ~((jaw[a] & lu[b]) | (~jaw[a] & ll[b])))
    B = sp.csr_matrix((w.ravel(), (np.repeat(v, 3), new[fb[f]].ravel())), (SKIN_END, len(ids)))
    inner = g["mouth_sock"][ids]
    G, B = G.tocoo(), B.tocoo()
    np.savez(out, ids=ids, faces=faces, uvs=uv, uv_faces=corner.reshape(-1, 3), rest=Y[ids], G_at=np.stack([G.row, G.col]), G=G.data,
        B_at=np.stack([B.row, B.col]), B=B.data, sock=inner, socket=g["eye_sockets"][ids], lips=g["upper_lip"][ids] * 1
        + g["lower_lip"][ids] * 2)
    log(f"{out}: {len(ids)} points, {len(faces)} faces; the head model's own points lie {np.median(d[SKIN[v]]) * 1e3:.2f} mm off "
        f"typically, {np.quantile(d[SKIN[v]], .99) * 1e3:.2f} at the 99th percentile")


if __name__ == "__main__":
    make()
