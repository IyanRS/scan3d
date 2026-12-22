"""Avatar -> texture maps on a mesh's UV layout, by short rays through the discs (no camera views).

Each texel of the map is a point on the mesh, with the mesh's normal there. A ray starts a little outside the
surface (SHELL) and goes in along the normal to as far inside; the discs it crosses are evaluated exactly as the
renderer draws them (2D Gaussians: centre, two axes, opacity, colour) and composited front to back. That gives,
per texel:
  - colour: what the avatar shows there (the discs' own colour, not one camera's picture of it: no blur from
    blending views, no seams between them);
  - coverage: how much of the ray the discs stopped (0 where the avatar has nothing near the mesh);
  - displacement: where along the ray the surface is (the depth at which half the light is stopped), as a
    signed distance from the mesh along its normal, + outward: the detail the mesh itself is too coarse for;
  - normal: the discs' composited normal (object space, rest pose).
The idea of baking by short rays along the normal is the same as nerfstudio's texture exporter (Apache-2.0);
this is our own code for 2D Gaussian discs.

    python -m scan3d.bake SUBJECT [TAG] [--size 2048] [--skin-only]   (onto the body from scan3d.underbody)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SHELL = 0.006     # m: rays start this far outside the mesh and go as far inside
K_CAND = 128      # discs considered per mesh face (the nearest to it)
CUTOFF = 3.0      # disc extent in standard deviations (as the rasterizer)
DISP_RANGE = 0.02  # m: the 16-bit displacement map spans -DISP_RANGE/2 .. +DISP_RANGE/2


def texel_samples(verts, faces, face_uv, T: int, raster=None):
    """The point and normal on the mesh under every texel the UV layout covers.
    Returns mask (T,T) bool, face (M,), bary (M,3), points (M,3), normals (M,3) (torch, on verts' device)."""
    from .texture import rasterize_uv
    fid, bary = rasterize_uv(np.asarray(face_uv, np.float32), T) if raster is None else raster
    mask = fid >= 0
    dev = verts.device
    f = torch.as_tensor(fid[mask], dtype=torch.long, device=dev)
    b = torch.as_tensor(bary[mask], dtype=verts.dtype, device=dev)
    fc = torch.as_tensor(np.asarray(faces), dtype=torch.long, device=dev)
    vn = torch.zeros_like(verts)
    fn = torch.cross(verts[fc[:, 1]] - verts[fc[:, 0]], verts[fc[:, 2]] - verts[fc[:, 0]], dim=-1)
    for i in range(3):
        vn.index_add_(0, fc[:, i], fn)
    vn = F.normalize(vn, dim=-1)
    tri = fc[f]
    p = (verts[tri] * b[..., None]).sum(1)
    n = F.normalize((vn[tri] * b[..., None]).sum(1), dim=-1)
    return mask, f, b, p, n


def face_candidates(verts, faces, discs, k=K_CAND, elems=2e7):
    """For each face, the k discs nearest the line through its centre along its normal, among those within the
    shell (plus their own extent) of the face's plane: the discs its texels' rays can cross. Also whether that
    reaches far enough: past the face's corners plus the extent of a large disc."""
    fc = torch.as_tensor(np.asarray(faces), dtype=torch.long, device=verts.device)
    tri = verts[fc]
    centre = tri.mean(1)
    fn = F.normalize(torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1)
    ext = CUTOFF * discs["scale"].max(1).values
    big = float(torch.quantile(ext[:: max(1, len(ext) // 100000)], 0.99))
    reach = (tri - centre[:, None]).norm(dim=-1).max(1).values + big
    x = discs["centre"]
    x2 = (x * x).sum(1)
    k = min(k, len(x))
    idx, far = [], []
    chunk = max(1, int(elems // max(len(x), 1)))     # faces per block: each (discs x faces) block ~80 MB
    for i in range(0, len(centre), chunk):
        c, n = centre[i:i + chunk], fn[i:i + chunk]
        h = x @ n.T - (c * n).sum(1)                                   # (N,f) height above each face's plane
        lat = (x2[:, None] + (c * c).sum(1) - 2 * x @ c.T - h * h).clamp(min=0)
        lat = torch.where(h.abs() <= SHELL + ext[:, None], lat, torch.full_like(lat, float("inf")))
        dd, ii = lat.T.topk(k, largest=False)
        idx.append(ii)
        far.append(dd[:, -1].sqrt())
    idx, far = torch.cat(idx), torch.cat(far)
    return idx, (far >= reach)


def composite(o, d, cand, discs, tmax):
    """Rays o + t d, t in [0, tmax], through the candidate discs (M,k) of each ray. discs: dict of centre (N,3),
    axes (N,3,3) (columns: first axis, second axis, normal), scale (N,2), opacity (N,), colour (N,C).
    Returns colour (M,C), coverage (M,), depth t where the light left first falls below one half (M,) (nan if it
    never does), normal (M,3)."""
    c = discs["centre"][cand]                               # (M,k,3)
    A = discs["axes"][cand]                                 # (M,k,3,3)
    n = A[..., 2]
    den = (d[:, None] * n).sum(-1)
    ok = den.abs() > 1e-4
    t = ((c - o[:, None]) * n).sum(-1) / torch.where(ok, den, torch.ones_like(den))
    x = o[:, None] + t[..., None] * d[:, None] - c
    s = discs["scale"][cand]
    u = (x * A[..., 0]).sum(-1) / s[..., 0]
    v = (x * A[..., 1]).sum(-1) / s[..., 1]
    r2 = u * u + v * v
    ok &= (t >= 0) & (t <= tmax) & (r2 <= CUTOFF ** 2)
    a = (discs["opacity"][cand] * torch.exp(-0.5 * r2)).clamp(max=0.999) * ok
    t = torch.where(ok, t, torch.full_like(t, float("inf")))
    t, order = t.sort(1)
    a = a.gather(1, order)
    keep = torch.cumprod(1 - a, 1)
    before = torch.cat([torch.ones_like(keep[:, :1]), keep[:, :-1]], 1)
    w = before * a                                          # each disc's share of the ray
    col = (w[..., None] * discs["colour"][cand].gather(1, order[..., None].expand(-1, -1, discs["colour"].shape[1]))).sum(1)
    cov = w.sum(1)
    nn = n.gather(1, order[..., None].expand(-1, -1, 3))
    nn = nn * torch.sign(-(nn * d[:, None]).sum(-1, keepdim=True))   # facing the ray's start
    nrm = F.normalize((w[..., None] * nn).sum(1), dim=-1)
    half = keep < 0.5
    first = half.float().argmax(1)
    depth = torch.where(half.any(1), t.gather(1, first[:, None])[:, 0], torch.full_like(cov, float("nan")))
    return col, cov, depth, nrm


def avatar_discs(params, keep=None):
    """The discs as the renderer draws them, in the avatar's rest space (optionally only those in `keep`)."""
    from .avatar import quat_to_mat   # the renderer's own convention
    p = {k: v.detach() for k, v in params.items()}
    if keep is not None:
        p = {k: v[keep] for k, v in p.items()}
    return dict(centre=p["means"], axes=quat_to_mat(p["quats"]), scale=torch.exp(p["scales"])[:, :2],
                opacity=torch.sigmoid(p["opacities"]).reshape(-1), colour=torch.sigmoid(p["colors"]))


@torch.no_grad()
def bake(verts, faces, face_uv, discs, T=2048, chunk=16384, log=print):
    """Maps (T,T,...) of colour, coverage, displacement (m, + outward; nan where no surface) and normal for the
    mesh (verts (V,3) torch, faces (F,3), face_uv (F,3,2)) from discs (avatar_discs)."""
    from .texture import rasterize_uv
    raster = rasterize_uv(np.asarray(face_uv, np.float32), T)
    mask, f, _, p, n = texel_samples(verts, faces, face_uv, T, raster)
    cand, enough = face_candidates(verts, faces, discs)
    if not bool(enough.all()):
        log(f"bake: {100 * (1 - float(enough.float().mean())):.1f}% of faces may miss discs (raise K_CAND)")
    C = discs["colour"].shape[1]
    out = dict(colour=torch.zeros(len(p), C, device=p.device), coverage=torch.zeros(len(p), device=p.device),
               disp=torch.zeros(len(p), device=p.device), normal=torch.zeros(len(p), 3, device=p.device))
    for i in range(0, len(p), chunk):
        sl = slice(i, i + chunk)
        o = p[sl] + SHELL * n[sl]
        col, cov, depth, nrm = composite(o, -n[sl], cand[f[sl]], discs, 2 * SHELL)
        out["colour"][sl], out["coverage"][sl], out["disp"][sl], out["normal"][sl] = col, cov, SHELL - depth, nrm
    maps = {}
    m = torch.as_tensor(mask, device=p.device)
    for k, v in out.items():
        full = torch.full((T, T) + v.shape[1:], float("nan") if k == "disp" else 0.0, device=p.device)
        full[m] = v
        maps[k] = full.cpu().numpy()
    maps["mask"] = mask
    maps["fid"], maps["bary"] = raster
    return maps


def fill_out(img, known, px=16):
    """Spreads each island's edge texels outward by px (so texture filtering at UV seams finds no black),
    and fills holes in from their surroundings."""
    img = img.astype(np.float32).copy()
    k = known.astype(np.float32)
    acc = img * k[..., None] if img.ndim == 3 else img * k
    for _ in range(px):
        blur = cv2.blur(acc, (3, 3))
        wk = cv2.blur(k, (3, 3))
        new = (wk > 0) & (k == 0)
        if not new.any():
            break
        fill = blur / np.maximum(wk, 1e-6)[..., None] if img.ndim == 3 else blur / np.maximum(wk, 1e-6)
        acc[new] = fill[new]
        k[new] = 1
    return acc


def save_maps(folder: Path, maps, name="body", linear=False):
    """colour PNG (sRGB), coverage PNG, displacement as 16-bit PNG (DISP_RANGE around a midlevel of one half:
    in Blender, a Displacement node with Midlevel 0.5 and Scale DISP_RANGE), normal PNG (object space)."""
    folder.mkdir(parents=True, exist_ok=True)
    known = maps["mask"] & (maps["coverage"] > 0.5)
    col = maps["colour"][..., :3] / np.maximum(maps["coverage"], 1e-6)[..., None]   # the surface's own colour
    if linear:
        col = np.where(col <= 0.0031308, 12.92 * col, 1.055 * np.clip(col, 0, None) ** (1 / 2.4) - 0.055)
    col = fill_out(np.clip(col, 0, 1), known)
    cv2.imwrite(str(folder / f"{name}_colour.png"), (col[..., ::-1] * 255 + 0.5).astype(np.uint8))
    cv2.imwrite(str(folder / f"{name}_coverage.png"), (np.clip(maps["coverage"], 0, 1) * 255 + 0.5).astype(np.uint8))
    disp = np.nan_to_num(maps["disp"], nan=0.0)
    disp = fill_out(np.where(known, disp, 0), known)
    disp16 = np.clip(disp / DISP_RANGE + 0.5, 0, 1) * 65535 + 0.5
    cv2.imwrite(str(folder / f"{name}_displacement.png"), disp16.astype(np.uint16))
    nrm = fill_out(maps["normal"] * 0.5 + 0.5, known)
    cv2.imwrite(str(folder / f"{name}_normal_object.png"), (np.clip(nrm, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))
    info = dict(displacement_range_m=DISP_RANGE, displacement_midlevel=0.5, shell_m=SHELL,
                covered_share=float(known.sum() / max(maps["mask"].sum(), 1)),
                displacement_median_mm=float(np.nanmedian(np.where(known, maps["disp"], np.nan)) * 1000) if known.any() else None)
    (folder / f"{name}_maps.json").write_text(json.dumps(info, indent=1))
    return info


def run_bake(subject, tag="", size=2048, skin_only=False, log=print):
    """Bakes the avatar onto the body under the clothes (scan3d.underbody), on the body model's UV layout,
    and writes a textured .glb next to it."""
    from .avatar import load_avatar, run_dir
    from .body_model import SMPLXLite  # noqa: F401
    from .glb import body_model_glb
    from .texture import load_uv
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fit, model, car, av, res = load_avatar(subject, dev, tag)
    folder = run_dir(subject, tag) / "underbody"
    r = torch.load(folder / "body.pt", map_location=dev)
    betas = r["betas"].to(dev).reshape(1, -1)
    offs = r["offsets"].to(dev)
    v = model.shaped(betas)[0][0] + offs
    keep = None
    if skin_only:
        lab = torch.load(run_dir(subject, tag) / "labels.pt", map_location=dev)
        keep = lab["votes"].argmax(1) == 0
        log(f"bake: skin discs only ({int(keep.sum())} of {len(keep)})")
    face_uv, how = load_uv(model, size, log=log)
    log(f"bake: {size}x{size} map, {how}, {len(av.params['means'])} discs")
    maps = bake(v, model.faces, face_uv, avatar_discs(av.params, keep), T=size, log=log)
    name = "body_skin" if skin_only else "body_all"
    linear = bool(res.get("linear"))      # an avatar trained without the light keeps colours in linear light
    info = save_maps(folder, maps, name, linear=linear)
    log(f"bake: {100 * info['covered_share']:.0f}% of the map covered by the avatar; median displacement "
        f"{info['displacement_median_mm']:.1f} mm; maps in {folder}")
    png = (folder / f"{name}_colour.png").read_bytes()
    body_model_glb(folder / f"{name}.glb", model, betas[0].cpu().numpy(), offs.cpu().numpy(), face_uv=face_uv,
                   texture_png=png)
    log(f"bake: {folder / (name + '.glb')}")
    if skin_only:   # the skin never filmed, filled in (scan3d.skinfill)
        from .skinfill import fill_skin
        face = np.isin(model.weights.argmax(1).cpu().numpy(), [15, 22, 23, 24])   # head, jaw, eyes: features
        filled, finfo, _ = fill_skin(model.faces, len(v), maps["fid"], maps["bary"], maps["colour"][..., :3],
                                     maps["coverage"], exclude=face, log=log)
        if linear:
            from .texture import linear_to_srgb
            filled = linear_to_srgb(filled)
        filled = fill_out(filled, maps["mask"])
        cv2.imwrite(str(folder / f"{name}_filled_colour.png"), (np.clip(filled, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))
        png = (folder / f"{name}_filled_colour.png").read_bytes()
        body_model_glb(folder / f"{name}_filled.glb", model, betas[0].cpu().numpy(), offs.cpu().numpy(),
                       face_uv=face_uv, texture_png=png)
        log(f"bake: {folder / (name + '_filled.glb')} (unseen skin filled in)")
    return info


def main(argv=None):
    import argparse
    from .paths import subject_dir
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("subject")
    ap.add_argument("tag", nargs="?", default="")
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--skin-only", action="store_true", help="only discs labelled skin (scan3d.underbody)")
    a = ap.parse_args(argv)
    run_bake(subject_dir(a.subject), a.tag, a.size, a.skin_only)


if __name__ == "__main__":
    main()
