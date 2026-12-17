"""Personal detail on top of the SMPL-X shape.

SMPL-X betas describe overall build only. Below the head every vertex gets one
smooth offset along its rest-pose normal (features ~5-6 cm across), so neck,
shoulders, arms and legs take the person's own shape. The head only scales per
axis: outlines show where cheeks and jaw are but not eyes, nose or mouth, and
free-form offsets there fold the face. Face features need face landmarks (a
separate stage). Offsets live in the rest pose and move with the skeleton.

Evidence, per used frame (pose and shape from the fit stay fixed):

* outline   - body vertices on the edge of the body's own silhouette (grazing,
              on the outer contour) must lie on the person's outline where that
              outline is skin and the vertex itself is bare skin in this footage
              (seen as skin in most frames where it faces the camera): pulled
              both in and out. This keeps a bare arm's edge from pulling a
              clothed belly out to it.
* inside    - where the outline is clothing or hair, the body edge only has to
              stay inside it. Loose clothes say nothing about how far inside the
              body is, so there the shape stays as the fit made it (W_CLOTH = 0
              turns the "within the clothing slack" pull off). Interior vertices
              get no data term: a stay-inside rule on them trusts segmentation
              errors (white trousers on a white stage, mic stands) too much.

Residuals are in metres at the vertex's depth and divided by what one pixel of
that frame is worth, so close-ups count more where they see more.

Priors: smoothness, small size, exact left/right symmetry and the known height.
Hands are left as SMPL-X makes them.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .body_model import J
from .body_fit import gmof
from .observe import SEG_BODY_SKIN, SEG_CLOTHES, SEG_FACE_SKIN

CLS_SKIN, CLS_CLOTH = 1, 2
VIS_RES = 160        # visibility / own-silhouette raster, per crop
W_INSIDE = 0.3     # clothing/hair outlines as an upper bound (segmentation is noisy there)
SMOOTH_STEPS = 30  # diffusion steps: offsets vary over ~5-6 cm, not per vertex
HEAD_SCALE = 0.15  # head may scale by up to +-15 % per axis
MAX_OFFSET = 0.05  # metres
INSIDE_MARGIN = 0.01  # metres a clothed edge may poke out before it counts
W_CLOTH = 0.0      # pull toward clothing outlines (0: clothes are an upper bound only)
PIX_SIGMA = 1.5      # outline noise, in pixels of the 384 px crop
MIN_SIGMA = 0.004    # metres: no frame is trusted beyond this


# ------------------------------------------------------------------ maps
def outline_maps(seg, sq, size):
    """Signed distance to the person's outline (crop units, + outside) and the
    class of the nearest outline pixel (0 ignore, 1 skin, 2 clothes)."""
    S = seg.shape[0]
    person = (seg > 0).astype(np.uint8)
    scale = (sq[2] - sq[0]) / S
    xs = sq[0] + (np.arange(S) + 0.5) * scale
    ys = sq[1] + (np.arange(S) + 0.5) * scale
    in_frame = ((ys[:, None] >= 0) & (ys[:, None] < size[1]) &
                (xs[None] >= 0) & (xs[None] < size[0])).astype(np.uint8)
    din = cv2.distanceTransform(person, cv2.DIST_L2, 5)
    dout = cv2.distanceTransform(1 - person, cv2.DIST_L2, 5)
    sdf = (dout - din) / S
    boundary = (person - cv2.erode(person, np.ones((3, 3), np.uint8))) > 0
    cls_px = np.zeros_like(person)
    cls_px[np.isin(seg, [SEG_BODY_SKIN, SEG_FACE_SKIN])] = CLS_SKIN
    cls_px[seg == SEG_CLOTHES] = CLS_CLOTH
    # an outline at the frame edge is the frame, not the body
    cls_px[cv2.erode(in_frame, np.ones((7, 7), np.uint8)) == 0] = 0
    if boundary.any():
        src = np.where(boundary, 0, 1).astype(np.uint8)
        _, lab = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(lab.max() + 1, np.uint8)
        lut[lab[boundary]] = cls_px[boundary]
        cls = lut[lab]
    else:
        cls = np.zeros_like(person)
    cls[in_frame == 0] = 0
    sdf[in_frame == 0] = -1.0          # unknown: never counts as outside
    return sdf.astype(np.float32), cls.astype(np.float32)


# ------------------------------------------------------------------ mesh helpers
def adjacency(faces, n, dev):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.concatenate([e, e[:, ::-1], np.stack([np.arange(n)] * 2, 1)]), axis=0)
    deg = np.bincount(e[:, 0], minlength=n).astype(np.float32)
    A = torch.sparse_coo_tensor(torch.as_tensor(np.ascontiguousarray(e.T)), torch.as_tensor(1 / deg[e[:, 0]]),
                                (n, n)).coalesce()
    return A.to(dev)


def smooth(A, x, k):
    x = x[:, None] if x.dim() == 1 else x
    for _ in range(k):
        x = torch.sparse.mm(A, x)
    return x[:, 0] if x.shape[1] == 1 else x


def vertex_normals(V, faces_t):
    """V (..., N, 3) -> unit vertex normals."""
    a, b, c = (V[..., faces_t[:, i], :] for i in range(3))
    fn = torch.cross(b - a, c - a, dim=-1)
    n = torch.zeros_like(V)
    for i in range(3):
        n = n.index_add(-2, faces_t[:, i], fn)
    return F.normalize(n, dim=-1)


# ------------------------------------------------------------------ visibility
@torch.no_grad()
def outline_vertices(Vc, uv, uv_out, faces, normals):
    """Weights (B,V) for vertices on the outer edge of the body's own silhouette:
    the normal grazes the view ray and the raster just outside the vertex, along
    its projected normal, is empty. uv_out: projection of V + 1 cm * normal."""
    B, N, _ = Vc.shape
    r = F.normalize(Vc, dim=-1)
    graze = torch.exp(-((normals * r).sum(-1) / 0.3) ** 2)
    out = torch.zeros(B, N, device=Vc.device)
    R = VIS_RES
    step = F.normalize(uv_out - uv, dim=-1) * (2.0 / R)        # 2 raster px outward
    probe = ((uv + step) * R).floor().long()
    here = (uv * R).floor().long()
    for b in range(B):
        occ = np.zeros((R, R), np.uint8)
        tri = np.round(uv[b].cpu().numpy()[faces] * R * 16).astype(np.int32)  # 4-bit subpixel
        cv2.fillPoly(occ, list(tri), 1, cv2.LINE_8, 4)
        occ = torch.as_tensor(occ, device=Vc.device)
        pr, hr = probe[b], here[b]
        inside = lambda q: ((q >= 0).all(-1) & (q < R).all(-1))
        ok = inside(hr) & inside(pr)
        prc, hrc = pr.clamp(0, R - 1), hr.clamp(0, R - 1)
        empty_out = occ[prc[:, 1], prc[:, 0]] == 0
        out[b] = graze[b] * (ok & empty_out).float()
    return out


@torch.no_grad()
def seen_as_skin(Vc, uv, normals, seg, R=VIS_RES):
    """Per frame and vertex: +1 seen as skin, -1 seen as clothes, 0 not seen.
    Seen = facing the camera and not behind other body parts (point z-buffer)."""
    B, N, _ = Vc.shape
    z = Vc[..., 2]
    facing = (normals * F.normalize(Vc, dim=-1)).sum(-1) < -0.3
    out = torch.zeros(B, N, device=Vc.device)
    for b in range(B):
        p = (uv[b] * R).floor().long()
        ok = (p >= 0).all(-1) & (p < R).all(-1)
        q = p[:, 1].clamp(0, R - 1) * R + p[:, 0].clamp(0, R - 1)
        buf = torch.full((R * R,), 1e9, device=Vc.device)
        buf.scatter_reduce_(0, q[ok], z[b][ok], "amin")
        vis = ok & facing[b] & (z[b] <= buf[q] + 0.03)
        S = seg[b].shape[0]
        ps = (uv[b] * S).floor().long().clamp(0, S - 1)
        c = seg[b][ps[:, 1], ps[:, 0]]
        sk = (c == SEG_BODY_SKIN) | (c == SEG_FACE_SKIN)
        out[b] = vis.float() * (sk.float() - (c == SEG_CLOTHES).float())
    return out


# ------------------------------------------------------------------ stage
def refine_detail(fitter, res, iters=300, log=print):
    m, o, dev = fitter.m, fitter.o, fitter.dev
    betas = torch.as_tensor(res["betas"], device=dev)[None]
    keys = [k for i, k in enumerate(o.keys) if res["used"][i]]
    ids = torch.as_tensor([i for i, k in enumerate(o.keys) if res["used"][i]], device=dev)
    go = torch.stack([torch.as_tensor(res["frames"][k][0]) for k in keys]).to(dev)
    pose = torch.stack([torch.as_tensor(res["frames"][k][1]) for k in keys]).to(dev)
    transl = torch.stack([torch.as_tensor(res["frames"][k][2]) for k in keys]).to(dev)
    extra = fitter.extra[ids]

    maps = [outline_maps(o.seg[i], o.sq[i].cpu().numpy(), o.size[i]) for i in ids.tolist()]
    sdf = torch.as_tensor(np.stack([a for a, _ in maps]), device=dev)[:, None]
    cls = torch.as_tensor(np.stack([b for _, b in maps]), device=dev)[:, None]

    faces_t = torch.as_tensor(m.faces.astype(np.int64), device=dev)
    nV = m.v_template.shape[0]
    A = adjacency(m.faces, nV, dev)
    v_rest, _ = m.shaped(betas)
    n_rest = vertex_normals(v_rest[0], faces_t)
    vt = m.v_template.cpu().numpy()
    dist, mirror = cKDTree(vt * np.array([-1, 1, 1])).query(vt)
    mirror = torch.as_tensor(mirror, device=dev)
    W = m.weights
    hands = W[:, [J["left_wrist"], J["right_wrist"]] + list(range(25, 55))].sum(1) > 0.3
    head_w = smooth(A, W[:, [J["head"], 22, 23, 24]].sum(1), 4)   # head, jaw, eyes
    free = (~hands & (head_w < 0.3)).float()
    mask = smooth(A, free, 6) * free           # zero on hands and head, ramps in
    _, j_rest = m.shaped(betas)
    head_c = j_rest[0, J["head"]]

    z_par = torch.zeros(nV, device=dev, requires_grad=True)
    s_par = torch.zeros(3, device=dev, requires_grad=True)     # head scale per axis
    opt = torch.optim.Adam([z_par, s_par], lr=1e-3)
    slack = fitter.clothes_slack
    chunk = 32
    n = len(keys)
    log(f"detail: {nV} vertex offsets (head: 3-axis scale) from {n} frames")

    def head_scale():
        return HEAD_SCALE * torch.tanh(s_par / HEAD_SCALE)

    def offsets():
        d = smooth(A, z_par, SMOOTH_STEPS)
        d = 0.5 * (d + d[mirror])                      # left/right symmetric
        d = mask * MAX_OFFSET * torch.tanh(d / MAX_OFFSET)
        D = d[:, None] * n_rest
        D = D + head_w.clamp(max=1)[:, None] * (v_rest[0] - head_c) * head_scale()
        return d, D

    def frame_terms(D, s, e, w_edge=None):
        idx = ids[s:e]
        out = m(betas, go[s:e], pose[s:e].view(-1, 21, 3), transl[s:e], extra[s:e], D)
        V = out.vertices
        uv = fitter.to_crop(fitter.project(V, idx), idx)
        cropw = o.sq[idx, 2] - o.sq[idx, 0]
        if w_edge is None:
            return V, uv, cropw
        grid = (uv * 2 - 1)[:, :, None]
        sd = F.grid_sample(sdf[s:e], grid, align_corners=False, padding_mode="zeros")[:, 0, :, 0]
        cl = F.grid_sample(cls[s:e], grid, mode="nearest", align_corners=False,
                           padding_mode="zeros")[:, 0, :, 0]
        per_m = o.focal[idx][:, None] / V[..., 2].clamp(min=0.3) / cropw[:, None]  # crop/m
        r = sd / per_m                                                     # metres, + outside
        sig = (PIX_SIGMA / 384 / per_m).clamp(min=MIN_SIGMA)
        we = w_edge[s:e]
        skin = we * (cl == CLS_SKIN) * skin_v
        cloth = we * (cl == CLS_CLOTH)
        L_out = (skin * gmof((r / sig) ** 2, 3.0)).sum()
        L_cl = (cloth * gmof((torch.relu(-r - slack) / sig) ** 2, 3.0)).sum()
        # only clear violations: one-sided noise would otherwise shrink clothed parts
        L_in = ((we - skin) * gmof((torch.relu(r - 2 * sig - INSIDE_MARGIN) / sig) ** 2, 3.0)).sum()
        return L_out, L_cl, L_in, float(skin.sum()), float(cloth.sum())

    # which vertices are bare skin in this footage (others: clothing upper bound only)
    seg_t = torch.as_tensor(np.stack([o.seg[i] for i in ids.tolist()]), device=dev)
    with torch.no_grad():
        votes = torch.zeros(nV, device=dev); seen = torch.zeros(nV, device=dev)
        for s_ in range(0, n, chunk):
            V, uv, _ = frame_terms(None, s_, min(s_ + chunk, n))
            v_ = seen_as_skin(V, uv, vertex_normals(V, faces_t), seg_t[s_:s_ + chunk])
            votes += v_.sum(0); seen += v_.abs().sum(0)
        skin_v = ((votes > 0) & (seen >= 3)).float()
        skin_v = (smooth(A, skin_v, 2) > 0.5).float()
    log(f"detail: {int(skin_v.sum())} of {nV} vertices seen as bare skin")

    w_edge = None
    for it in range(iters):
        if it % 50 == 0:
            with torch.no_grad():
                _, D = offsets()
                ws = []
                for s in range(0, n, chunk):
                    V, uv, cropw = frame_terms(D, s, min(s + chunk, n))
                    idx = ids[s:s + chunk]
                    nrm = vertex_normals(V, faces_t)
                    uv_out = fitter.to_crop(fitter.project(V + 0.01 * nrm, idx), idx)
                    ws.append(outline_vertices(V, uv, uv_out, m.faces, nrm))
                w_edge = torch.cat(ws)
                norm = float(w_edge.sum()) + 1.0
        opt.zero_grad()
        d, D = offsets()
        tot = {"outline": 0.0, "clothes": 0.0, "inside": 0.0}
        for s in range(0, n, chunk):
            L_out, L_cl, L_in, _, _ = frame_terms(D, s, min(s + chunk, n), w_edge)
            loss = (L_out + W_CLOTH * L_cl + W_INSIDE * L_in) / norm * 50
            loss.backward(retain_graph=True)
            tot["outline"] += L_out.item() / norm * 50
            tot["clothes"] += W_CLOTH * L_cl.item() / norm * 50
            tot["inside"] += W_INSIDE * L_in.item() / norm * 50
        d, D = offsets()
        P = {"size": 0.02 * ((1 + 9 * (1 - skin_v)) * d ** 2).mean() / 0.015 ** 2,
             "smooth": 0.2 * ((d - smooth(A, d, 1)) ** 2).mean() / 0.001 ** 2,
             "head": 0.01 * (head_scale() ** 2).sum() / 0.05 ** 2}
        if fitter.height_m:
            v = v_rest[0] + D
            P["height"] = 5000 * ((v[:, 1].max() - v[:, 1].min()) - fitter.height_m) ** 2
        sum(P.values()).backward()
        opt.step()
        if it % 50 == 0 or it == iters - 1:
            tot.update({k: float(v) for k, v in P.items()})
            log(f"  detail {it:4d}  " + "  ".join(f"{k}={v:.4f}" for k, v in tot.items()) +
                f"  |d| mean {float(d.abs().mean()) * 100:.2f} cm, max {float(d.abs().max()) * 100:.1f} cm"
                f"  head scale {[round(float(x) * 100, 1) for x in head_scale()]} %")
    with torch.no_grad():
        _, D = offsets()
    return D.cpu().numpy().astype(np.float32)
