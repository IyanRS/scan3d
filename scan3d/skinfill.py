"""Skin the footage never showed (under clothes, under hair), filled in for the body's colour map.

The colour map from scan3d.bake (skin discs only) covers what was filmed. The rest is filled in two layers:
  - the overall colour: each body vertex takes the mean of the seen texels around it, and the unseen vertices are
    filled smoothly between the seen ones (harmonic interpolation over the mesh: each is the average of its
    neighbours, the seen ones held), then read back per texel. Done on the mesh, not the image, so it runs
    across UV seams without breaks;
  - the fine detail (pores, small marks): the seen skin minus its overall colour, cut into patches and laid over
    the unseen parts at random, overlapping with smooth windows (scaled so the overlap keeps the detail's
    strength). Patches come from skin away from the face, so no eyebrows or lips are copied onto a back.
Seen texels are kept as they are; partly seen ones are blended.

This is a plain, reasonable estimate: a learned skin model would do better at the fine detail, and the colour
keeps whatever light the bake carried (see the colour-without-light work).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

PATCH = 32        # texels per side of a detail patch
SEEN_FROM = 0.3   # coverage at which a texel starts to count as seen (full weight at SEEN_FULL)
SEEN_FULL = 0.9


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def adjacency(faces, nv):
    f = np.asarray(faces)
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(nv, nv)).tocsr()
    A.data[:] = 1.0
    return A


def harmonic_fill(faces, val, known):
    """val (V,C) with rows `known` (V,) bool held; the others set so each is its neighbours' mean."""
    nv = len(val)
    A = adjacency(faces, nv)
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    u = np.where(~known)[0]
    k = np.where(known)[0]
    out = val.copy()
    if len(u) == 0 or len(k) == 0:
        return out
    Luu = L[u][:, u].tocsc()
    rhs = -(L[u][:, k] @ val[k])
    solve = spl.factorized(Luu)
    out[u] = np.stack([solve(rhs[:, c]) for c in range(val.shape[1])], 1)
    return out


def detail_layer(res, ok, T, P=PATCH, seed=0):
    """A (T,T,C) layer of detail made of random (P,P) patches of `res` taken where `ok` holds throughout,
    overlap-added on a half-patch grid with Hann windows, divided by the root of the summed squared windows
    (independent patches: the result keeps the patches' strength)."""
    rng = np.random.default_rng(seed)
    C = res.shape[-1]
    okc = np.cumsum(np.cumsum(ok.astype(np.int64), 0), 1)
    okc = np.pad(okc, ((1, 0), (1, 0)))
    full = okc[P:, P:] - okc[:-P, P:] - okc[P:, :-P] + okc[:-P, :-P]     # texels ok in each (P,P) window
    ys, xs = np.nonzero(full == P * P)
    if len(ys) == 0:
        return np.zeros((T, T, C), np.float32), 0
    win = np.hanning(P + 2)[1:-1]
    w = np.outer(win, win)[..., None]
    acc = np.zeros((T + P, T + P, C))
    wsum = np.zeros((T + P, T + P, 1))
    h = P // 2
    for y in range(-h, T, h):
        for x in range(-h, T, h):
            j = rng.integers(len(ys))
            patch = res[ys[j]:ys[j] + P, xs[j]:xs[j] + P]
            if rng.random() < 0.5:                       # mirrored and turned copies: fewer visible repeats
                patch = patch[:, ::-1]
            patch = np.rot90(patch, int(rng.integers(4)))
            acc[y + h:y + h + P, x + h:x + h + P] += w * patch
            wsum[y + h:y + h + P, x + h:x + h + P] += w * w
    out = acc[h:h + T, h:h + T] / np.sqrt(np.maximum(wsum[h:h + T, h:h + T], 1e-6))
    return out.astype(np.float32), len(ys)


def fill_skin(faces, nv, fid, bary, colour, coverage, exclude=None, seed=0, log=print):
    """faces (F,3), nv vertices; fid (T,T) face of each texel (-1 none), bary (T,T,3) (scan3d.texture.rasterize_uv);
    colour (T,T,C) composited (as from the bake: colour times coverage), coverage (T,T);
    exclude (V,) bool: vertices whose skin isn't used for detail (the face's features).
    Returns the filled colour (T,T,C), a dict of figures, and the two layers (overall colour, detail)."""
    T = fid.shape[0]
    faces = np.asarray(faces)
    m = fid >= 0
    a = smoothstep(SEEN_FROM, SEEN_FULL, coverage) * m
    seen = a > 0
    col = np.where(seen[..., None], colour / np.maximum(coverage, 1e-6)[..., None], 0)
    # the overall colour: per vertex, then filled over the mesh
    tri = faces[fid[seen]]                                          # (n,3)
    wv = bary[seen] * a[seen][:, None]
    C = colour.shape[-1]
    vsum = np.zeros((nv, C))
    vw = np.zeros(nv)
    for c in range(3):
        np.add.at(vsum, tri[:, c], wv[:, c:c + 1] * col[seen])
        np.add.at(vw, tri[:, c], wv[:, c])
    known = vw > 1.0                                                # about a texel's worth of seen skin or more
    vcol = np.where(known[:, None], vsum / np.maximum(vw, 1e-9)[:, None], 0)
    vcol = harmonic_fill(faces, vcol, known)
    low = np.zeros((T, T, C))
    low[m] = (vcol[faces[fid[m]]] * bary[m][..., None]).sum(1)
    # the detail: seen skin minus its overall colour, from away from the excluded vertices
    src = a >= 1
    if exclude is not None:
        bad = np.zeros((T, T), bool)
        bad[m] = np.asarray(exclude)[faces[fid[m]]].any(1)
        src &= ~bad
    res = np.where(src[..., None], col - low, 0)
    detail, n_src = detail_layer(res, src, T, seed=seed)
    filled = np.clip(low + detail, 0, 1)
    out = a[..., None] * col + (1 - a[..., None]) * filled
    out[~m] = 0
    info = dict(seen_share=float(a[m].mean()), seen_vertices=float(known.mean()), detail_sources=int(n_src),
                detail_std_seen=float(res[src].std()) if src.any() else 0.0,
                detail_std_filled=float(detail[m & (a == 0)].std()) if (m & (a == 0)).any() else 0.0)
    log(f"skinfill: {100 * info['seen_share']:.0f}% of the map seen, {100 * info['seen_vertices']:.0f}% of vertices; "
        f"detail from {n_src} patch positions, strength seen {info['detail_std_seen']:.3f} / filled "
        f"{info['detail_std_filled']:.3f}")
    return out.astype(np.float32), info, (low.astype(np.float32), detail)
