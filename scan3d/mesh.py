"""Avatar -> mesh. The avatar is rendered from all round in a rest pose; its depth maps are fused into a
truncated signed distance volume (TSDF), whose zero surface becomes the mesh (surface nets: one vertex
per volume cell the surface crosses, one quad per volume edge it crosses). Each vertex then takes the
avatar's colour from the views that see it.

The mesh still has clothes and hair: it is the measured surface, the input for the body underneath.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

VOXEL = 0.003       # m; a finger is about 5 voxels thick
TRUNC = 4           # truncation distance, voxels
VIEWS = 120         # cameras on a sphere round the avatar
RES = 2048          # px, square renders: about 1.2 mm per pixel on a standing person
ALPHA_MIN = 0.5     # a pixel shows the surface from this coverage on
MARGIN = 0.03       # m round the discs' extent
SEE_TOL = 2.0       # voxels: a vertex is seen in a view if it is this close to the view's depth


# ------------------------------------------------------------------ generic: volume and surface
def sphere_dirs(n):
    """n directions spread evenly over the sphere (Fibonacci), y up."""
    i = torch.arange(n, dtype=torch.float32) + 0.5
    phi = torch.acos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return torch.stack([torch.sin(phi) * torch.cos(th), torch.cos(phi), torch.sin(phi) * torch.sin(th)], -1)


def look_at(cam, target):
    """World -> camera rotation (OpenCV: x right, y down, z forward), world y up."""
    fwd = F.normalize(target - cam, dim=0)
    up = torch.tensor([0., 1, 0], device=cam.device)
    if abs(float(fwd @ up)) > 0.99:
        up = torch.tensor([0., 0, 1], device=cam.device)
    down = F.normalize(-up + (up @ fwd) * fwd, dim=0)
    return torch.stack([torch.cross(down, fwd, dim=0), down, fwd])


class Tsdf:
    """A box of voxels holding the truncated, averaged signed distance to the surface seen
    (negative inside) and how many views measured it."""

    def __init__(self, lo, hi, voxel, trunc_vox=TRUNC, dev="cuda"):
        self.lo = torch.as_tensor(lo, dtype=torch.float32, device=dev)
        self.voxel = voxel
        self.trunc = trunc_vox * voxel
        self.shape = tuple(int(math.ceil(float(x))) + 1 for x in (torch.as_tensor(hi, device=dev) - self.lo) / voxel)
        self.d = torch.ones(self.shape, device=dev)
        self.w = torch.zeros(self.shape, device=dev)

    def fuse(self, depth, mask, K, R, cam, chunk_x=48):
        """One view: z-depth (h,w), mask (h,w) of pixels that show the surface, intrinsics K,
        world -> camera rotation R, camera position cam. Pixels without surface carve free space,
        except next to the outline, where a pixel may be partly covered."""
        h, w = depth.shape
        free = -F.max_pool2d(-(~mask).float()[None, None], 3, 1, 1)[0, 0] > 0.5
        X, Y, Z = self.shape
        dev = self.d.device
        ys = self.lo[1] + torch.arange(Y, device=dev) * self.voxel
        zs = self.lo[2] + torch.arange(Z, device=dev) * self.voxel
        for x0 in range(0, X, chunk_x):
            xs = self.lo[0] + torch.arange(x0, min(X, x0 + chunk_x), device=dev) * self.voxel
            P = torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij"), -1)
            Pc = (P - cam) @ R.T
            z = Pc[..., 2]
            u = K[0, 0] * Pc[..., 0] / z.clamp(min=1e-6) + K[0, 2]
            v = K[1, 1] * Pc[..., 1] / z.clamp(min=1e-6) + K[1, 2]
            ui, vi = u.round().long(), v.round().long()
            ins = (z > 1e-3) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            ui, vi = ui.clamp(0, w - 1), vi.clamp(0, h - 1)
            dd, mm, ff = depth[vi, ui], mask[vi, ui], free[vi, ui]
            sdf = torch.where(mm, dd - z, torch.full_like(z, self.trunc))      # nothing there: free space
            upd = ins & (sdf > -self.trunc) & (mm | ff)
            val = (sdf / self.trunc).clamp(max=1.0)
            # behind the surface a view knows less the deeper it goes (the far side of a finger is
            # outside again): its vote fades to nothing at the truncation distance
            wgt = torch.where(val >= 0, torch.ones_like(val), (1 + val).clamp(min=0)) * upd
            sl = slice(x0, x0 + len(xs))
            dw, ww = self.d[sl], self.w[sl]
            self.d[sl] = torch.where(wgt > 0, (dw * ww + val * wgt) / (ww + wgt).clamp(min=1e-6), dw)
            self.w[sl] = ww + wgt

    def surface(self):
        v, f = surface_nets(self.d, self.w > 0)
        return v * self.voxel + self.lo, f


def surface_nets(s, valid):
    """The zero surface of a sampled field s (X,Y,Z), negative inside, where valid: vertices (n,3)
    in voxel units and triangles (m,3), facing outwards."""
    dev = s.device
    X, Y, Z = s.shape
    ins = s < 0
    pos_sum = torch.zeros(X - 1, Y - 1, Z - 1, 3, device=dev)
    cnt = torch.zeros(X - 1, Y - 1, Z - 1, device=dev)
    edges = []
    for a in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[a], sl1[a] = slice(0, -1), slice(1, None)
        s0, s1 = s[tuple(sl0)], s[tuple(sl1)]
        cross = (ins[tuple(sl0)] != ins[tuple(sl1)]) & valid[tuple(sl0)] & valid[tuple(sl1)]
        t = (s0 / (s0 - s1).where(cross, torch.ones_like(s0))).clamp(0, 1)
        idx = torch.stack(torch.meshgrid(*[torch.arange(n, device=dev, dtype=torch.float32)
                                           for n in cross.shape], indexing="ij"), -1)
        p = idx.clone()
        p[..., a] += t
        p = p * cross[..., None]
        # the 4 cells that share each edge along axis a: offsets 0/-1 on the two other axes
        b, c = (a + 1) % 3, (a + 2) % 3                 # cyclic, so b x c = +a
        for ob in (0, 1):
            for oc in (0, 1):
                src = [slice(None)] * 3
                dst = [slice(None)] * 3
                src[a] = slice(None); dst[a] = slice(None)
                n_b, n_c = s.shape[b] - 1, s.shape[c] - 1
                src[b], dst[b] = slice(ob, ob + n_b), slice(0, n_b)
                src[c], dst[c] = slice(oc, oc + n_c), slice(0, n_c)
                pos_sum[tuple(dst)] += p[tuple(src)]
                cnt[tuple(dst)] += cross[tuple(src)].float()
        edges.append((a, b, c, cross, ins[tuple(sl0)]))
    has = cnt > 0
    vid = torch.full(has.shape, -1, dtype=torch.long, device=dev)
    vid[has] = torch.arange(int(has.sum()), device=dev)
    verts = pos_sum[has] / cnt[has][:, None]
    quads = []
    for a, b, c, cross, inside_lo in edges:
        e = torch.nonzero(cross)                       # (k,3) lower voxel of each crossing edge
        e = e[(e[:, b] >= 1) & (e[:, c] >= 1) & (e[:, b] < s.shape[b] - 1) & (e[:, c] < s.shape[c] - 1)]
        # cells round the edge, counter-clockwise in the (b, c) plane: normal along +a
        cells = []
        for db, dc in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            q = e.clone()
            q[:, b] += db
            q[:, c] += dc
            cells.append(vid[q[:, 0], q[:, 1], q[:, 2]])
        quad = torch.stack(cells, -1)
        flip = ~inside_lo[e[:, 0], e[:, 1], e[:, 2]]     # inside above the edge: normal along -a
        quad[flip] = quad[flip].flip(-1)
        quads.append(quad[(quad >= 0).all(-1)])
    q = torch.cat(quads) if quads else torch.zeros(0, 4, dtype=torch.long, device=dev)
    faces = torch.cat([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return verts, faces


def keep_largest(verts, faces):
    """The largest connected piece of a mesh (floaters and specks dropped)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    f = faces.cpu().numpy()
    n = len(verts)
    g = coo_matrix((np.ones(len(f) * 3), (f.ravel(), np.roll(f, 1, 1).ravel())), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    big = np.bincount(lab[f[:, 0]]).argmax()
    keep_f = lab[f[:, 0]] == big
    used = np.zeros(n, bool)
    used[f[keep_f].ravel()] = True
    remap = -np.ones(n, np.int64)
    remap[used] = np.arange(used.sum())
    return verts[torch.as_tensor(used, device=verts.device)], torch.as_tensor(remap[f[keep_f]], device=faces.device)


def vertex_normals(v, f):
    n = torch.zeros_like(v)
    fn = torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=-1)
    for i in range(3):
        n.index_add_(0, f[:, i], fn)
    return F.normalize(n, dim=-1)


# ------------------------------------------------------------------ the avatar's mesh
def rest_body(car):
    """The rest pose the mesh is made in: arms down at about 45 degrees (an A pose)."""
    from .body_model import J
    dev = car.v_canon.device
    pose = torch.zeros(21, 3, device=dev)
    pose[J["left_shoulder"] - 1, 2] = -1.0
    pose[J["right_shoulder"] - 1, 2] = 1.0
    z3 = torch.zeros(3, device=dev)
    return car.body(z3, pose, z3, torch.zeros(33, 3, device=dev), None)


def view_of(b, R, cam):
    """The posed body b seen from a camera at cam with rotation R (world -> camera)."""
    bb = dict(b)
    bb["Tv"] = b["Tv"].clone()
    bb["Tv"][:, :3, :3] = R @ b["Tv"][:, :3, :3]
    bb["Tv"][:, :3, 3] = (b["Tv"][:, :3, 3] - cam) @ R.T
    bb["R"] = R @ b["R"]
    return bb


def surface_colour(rgb, alpha, res):
    """Rendered premultiplied colours -> the surface's colour, sRGB-encoded: with an avatar trained
    with light (scan3d/light.py) its own colour in daylight, else the colour as learned."""
    c = rgb / alpha.clamp(min=1e-4)
    if res.get("linear"):
        from .light import tint_gains, to_srgb
        c = c * res.get("exposure", 1.0)
        if "tint" in res:
            c = c / tint_gains(res["tint"]).to(c.device)
        c = to_srgb(c)
    return c.clamp(0, 1)


@torch.no_grad()
def avatar_mesh(subject: Path, voxel=VOXEL, views=VIEWS, res_px=RES, log=print):
    from .avatar import load_avatar
    dev = "cuda"
    t0 = time.time()
    fit, model, car, av, res = load_avatar(subject, dev)
    b = rest_body(car)
    p = av.params
    idx, wts = av.nn
    x, _ = car.carry(b, p["means"], None, idx, wts)
    solid = torch.sigmoid(p["opacities"]) > 0.3
    xs = x[solid]
    lo = torch.quantile(xs[:: max(1, len(xs) // 200000)], 0.0005, dim=0) - MARGIN
    hi = torch.quantile(xs[:: max(1, len(xs) // 200000)], 0.9995, dim=0) + MARGIN
    centre, radius = (lo + hi) / 2, float((hi - lo).norm() / 2)
    dist = radius * 2.5
    half = math.asin(radius / dist) * 1.03
    fpx = res_px / 2 / math.tan(half)
    K = torch.tensor([[fpx, 0, res_px / 2], [0, fpx, res_px / 2], [0, 0, 1]], device=dev)
    vol = Tsdf(lo, hi, voxel, dev=dev)
    log(f"mesh: volume {vol.shape} voxels of {voxel * 1000:.0f} mm, {views} views of {res_px} px")
    cams = [(centre + d.to(dev) * dist) for d in sphere_dirs(views)]
    black = torch.zeros(3, device=dev)
    for cam in cams:
        R = look_at(cam, centre)
        out = av.render(car, view_of(b, R, cam), K, (res_px, res_px), black)
        alpha = out[1][0, ..., 0]
        depth = out[5][0, ..., 0]                       # median depth: the surface, not a blend
        vol.fuse(depth, alpha > ALPHA_MIN, K, R, cam)
    verts, faces = vol.surface()
    n0 = len(verts)
    verts, faces = keep_largest(verts, faces)
    log(f"mesh: {len(verts)} vertices, {len(faces)} triangles ({n0 - len(verts)} vertices in loose pieces dropped), "
        f"{time.time() - t0:.0f}s")
    # colours: each view's render, weighted by how squarely the view sees the vertex
    nrm = vertex_normals(verts, faces)
    acc = torch.zeros(len(verts), 3, device=dev)
    wsum = torch.zeros(len(verts), device=dev)
    for cam in cams:
        R = look_at(cam, centre)
        out = av.render(car, view_of(b, R, cam), K, (res_px, res_px), black)
        col = surface_colour(out[0][0, ..., :3], out[1][0], res)
        depth = out[5][0, ..., 0]
        Pc = (verts - cam) @ R.T
        z = Pc[:, 2].clamp(min=1e-6)
        u = (K[0, 0] * Pc[:, 0] / z + K[0, 2]).round().long().clamp(0, res_px - 1)
        v = (K[1, 1] * Pc[:, 1] / z + K[1, 2]).round().long().clamp(0, res_px - 1)
        facing = (nrm * F.normalize(cam - verts, dim=-1)).sum(-1)
        seen = ((depth[v, u] - Pc[:, 2]).abs() < SEE_TOL * voxel) & (out[1][0, v, u, 0] > ALPHA_MIN) & (facing > 0.2)
        wv = facing.clamp(min=0) ** 2 * seen
        acc += col[v, u] * wv[:, None]
        wsum += wv
    colours = acc / wsum.clamp(min=1e-6)[:, None]
    unseen = wsum <= 0
    if unseen.any() and not unseen.all():      # never seen squarely: the nearest seen vertex's colour
        from .avatar import knn
        seen_i = torch.nonzero(~unseen)[:, 0]
        nn, _ = knn(verts[unseen], verts[seen_i], k=1, chunk=max(1, int(5e7 // len(seen_i))))
        colours[unseen] = colours[seen_i[nn[:, 0]]]
    log(f"mesh: {int(unseen.sum())} vertices never seen squarely took their neighbours' colour")
    return verts, faces, colours, nrm


def preview(verts, colours, nrm, path: Path, views=4, h=800):
    """The mesh's vertices splatted from a few angles: colour on top, shaded surface below."""
    v = verts - (verts.max(0).values + verts.min(0).values) / 2
    height = float(v[:, 1].max() - v[:, 1].min())
    s = h * 0.92 / height
    w = int(h * 0.6)
    rows = [[], []]
    for a in np.linspace(0, 2 * np.pi, views, endpoint=False):
        c, si = math.cos(a), math.sin(a)
        x = v[:, 0] * c - v[:, 2] * si
        z = v[:, 0] * si + v[:, 2] * c
        n_z = nrm[:, 0] * si + nrm[:, 2] * c
        u = (x * s + w / 2).round().long()
        y = (-v[:, 1] * s + h / 2).round().long()
        ok = (u >= 0) & (u < w) & (y >= 0) & (y < h)
        pix = (y * w + u)[ok]
        zbuf = torch.full((h * w,), float("inf"), device=v.device)
        zbuf.scatter_reduce_(0, pix, -z[ok], "amin")                       # nearest to a viewer at +z
        front = (-z[ok]) <= zbuf[pix] + 1e-6
        img = torch.ones(h * w, 3, device=v.device)
        shade = torch.ones(h * w, 3, device=v.device)
        img[pix[front]] = colours[ok][front]
        g = (0.25 + 0.75 * n_z[ok][front].clamp(min=0))[:, None].expand(-1, 3)
        shade[pix[front]] = g
        for r, im in zip(rows, (img, shade)):
            im = im.reshape(h, w, 3).permute(2, 0, 1)[None]
            im = -F.max_pool2d(-im, 3, 1, 1)                               # close pinholes between vertices
            r.append(im[0].permute(1, 2, 0))
    out = torch.cat([torch.cat(r, 1) for r in rows], 0)
    cv2.imwrite(str(path), (out.clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1])


def run_mesh(subject: Path, voxel=VOXEL, log=print):
    import trimesh
    verts, faces, colours, nrm = avatar_mesh(subject, voxel, log=log)
    out = subject / "avatar" / "mesh.ply"
    m = trimesh.Trimesh(verts.cpu().numpy(), faces.cpu().numpy(),
                        vertex_colors=(colours.cpu().numpy() * 255).round().astype(np.uint8), process=False)
    m.export(out)
    log(f"mesh: {out} (watertight: {m.is_watertight}; Y up, metres; open in Blender with File > Import > PLY)")
    p = subject / "avatar" / "mesh.jpg"
    preview(verts, colours, nrm, p)
    log(f"mesh preview (colour, surface): {p}")
    return out
