"""Bake a skin texture for the fitted body from the video frames.

Every texel of the UV layout is a fixed point on the body surface. For each fitted
frame, that point is posed with the frame's fitted pose, projected into the
original full-resolution video frame and, if it is visible there and lands on
skin (per the segmentation, never on clothes or hair), its colour is collected.

* Visibility: a z-buffer splatted from the texel points themselves (GPU).
* Weighting: favours head-on, close-up views (cos^3 of the viewing angle, times
  pixels per metre), so the face comes from close-ups.
* Lighting: concert/stage light changes colour and brightness per shot. Each frame
  is white-balanced and exposure-matched by scaling its skin colour to the median
  skin colour over all frames. Shading is still baked in (it is not a relit albedo).
* Unseen areas (under clothes, scalp, soles): vertex colours are diffused over the
  mesh from the seen skin, so fills follow the body across UV seams.

Writes export/texture_albedo.png (sRGB), export/texture_coverage.png and
export/uv.npz (one UV per face corner).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .body_model import SMPLXLite
from .observe import CROP, SEG_BODY_SKIN, SEG_FACE_SKIN
from .paths import MODELS, smplx_path

TEX = 2048
# Absolute brightness can't be recovered from video: the median skin albedo is set
# to this linear luminance (sRGB ~ 0.55, a medium skin tone). Rescale in Blender.
SKIN_LUMA = 0.27


def sh9(n: torch.Tensor) -> torch.Tensor:
    """Real spherical-harmonics basis up to order 2 for unit normals (k,3) -> (k,9)."""
    x, y, z = n.unbind(-1)
    return torch.stack([torch.ones_like(x), y, z, x, x * y, y * z, 3 * z * z - 1, x * z,
                        x * x - y * y], -1)


# ------------------------------------------------------------------ UV layout
def _uv_from_obj(path: Path, faces: np.ndarray) -> np.ndarray:
    vt, fv, ft = [], [], []
    for line in path.read_text().splitlines():
        if line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            c = [p.split("/") for p in line.split()[1:4]]
            fv.append([int(x[0]) - 1 for x in c])
            ft.append([int(x[1]) - 1 for x in c])
    vt, fv, ft = np.array(vt), np.array(fv), np.array(ft)
    lookup = {tuple(sorted(f)): (f, t) for f, t in zip(fv.tolist(), ft.tolist())}
    uv = np.zeros((len(faces), 3, 2), np.float32)
    for i, f in enumerate(faces.tolist()):
        of, ot = lookup[tuple(sorted(f))]
        for k, v in enumerate(f):
            uv[i, k] = vt[ot[of.index(v)]]
    return uv


def _auto_uv(verts: np.ndarray, faces: np.ndarray, size: int) -> np.ndarray:
    """Automatic UV atlas with xatlas: the densest texel spacing that fits one map."""
    import xatlas
    for tpu in range(int(size * 0.6), 100, -50):              # texels per metre
        atlas = xatlas.Atlas()
        atlas.add_mesh(verts.astype(np.float32), faces.astype(np.uint32))
        po = xatlas.PackOptions()
        po.resolution, po.texels_per_unit, po.padding = size, tpu, 4
        po.bilinear, po.blockAlign = True, True
        atlas.generate(pack_options=po)
        if atlas.atlas_count == 1:
            vmap, idx, uvs = atlas[0]
            assert (vmap[idx] == faces).all(), "xatlas changed the face order"
            return uvs[idx].astype(np.float32)
    raise RuntimeError("could not fit a UV atlas")


def load_uv(model: SMPLXLite, size: int = TEX, log=print):
    official = MODELS / "smplx" / "smplx_uv.obj"
    if official.exists():
        return _uv_from_obj(official, model.faces), "official SMPL-X UV"
    cache = MODELS / "smplx" / f"smplx_uv_auto_{size}.npz"
    if not cache.exists():
        log("creating a UV layout (once)...")
        np.savez(cache, uv=_auto_uv(model.v_template.cpu().numpy(), model.faces, size))
    return np.load(cache)["uv"], "automatic UV atlas (xatlas)"


def rasterize_uv(uv: np.ndarray, T: int):
    """Texel -> (face, barycentric). Texture row 0 is v = 1 (top), as images are stored."""
    fid = np.full((T, T), -1, np.int32)
    bary = np.zeros((T, T, 3), np.float32)
    P = np.stack([uv[..., 0] * T, (1 - uv[..., 1]) * T], -1)        # (F,3,2) in texel units
    for f, (a, b, c) in enumerate(P):
        lo = np.floor(np.minimum(np.minimum(a, b), c)).astype(int).clip(0, T - 1)
        hi = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int).clip(0, T - 1)
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        px, py = xs + 0.5, ys + 0.5
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / d
        w1 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / d
        w2 = 1 - w0 - w1
        m = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        fid[ys[m], xs[m]] = f
        bary[ys[m], xs[m]] = np.stack([w0[m], w1[m], w2[m]], -1)
    return fid, bary


# ------------------------------------------------------------------ helpers
def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def vertex_normals(v: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    fn = torch.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]], dim=-1)
    n = torch.zeros_like(v).index_add_(0, faces.reshape(-1), fn.repeat_interleave(3, 0))
    return F.normalize(n, dim=-1)


def read_frames(video: str, wanted: list[int]):
    """Yield (frame_index, bgr) for the wanted frames, decoding sequentially (exact)."""
    wanted = sorted(set(wanted))
    cap = cv2.VideoCapture(video)
    i, k = 0, 0
    while k < len(wanted) and cap.grab():
        if i == wanted[k]:
            ok, frame = cap.retrieve()
            if ok:
                yield i, frame
            k += 1
        i += 1
    cap.release()


# ------------------------------------------------------------------ bake
@torch.no_grad()
def run_texture(subject: Path, size: int = TEX, log=print):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fit = torch.load(subject / "fit.pt", weights_only=False)
    model = SMPLXLite(smplx_path(fit["gender"]), num_betas=len(fit["betas"]), device=dev)
    uv, uv_kind = load_uv(model, size, log)
    log(f"UV layout: {uv_kind}")
    fid, bary = rasterize_uv(uv, size)
    valid = fid >= 0
    tex_idx = np.nonzero(valid.reshape(-1))[0]
    faces_t = torch.as_tensor(model.faces, device=dev)
    tf = torch.as_tensor(fid.reshape(-1)[tex_idx], device=dev, dtype=torch.long)   # (K,)
    tb = torch.as_tensor(bary.reshape(-1, 3)[tex_idx], device=dev)                   # (K,3)
    tv = faces_t[tf]                                                                 # (K,3)
    K = len(tex_idx)
    log(f"{K} texels ({100 * K / size ** 2:.0f}% of a {size}px map)")

    # frames: group by video, keep frames the fit trusted
    obs_files = {f.stem: f for f in (subject / "obs").glob("*.npz")}
    keys = list(fit["frames"])
    used = fit.get("used")
    by_vid = defaultdict(list)
    for i, k in enumerate(keys):
        if used is not None and not bool(used[i]):
            continue
        vid, fr = k.rsplit(":", 1)
        by_vid[vid].append(int(fr))

    betas = torch.as_tensor(fit["betas"], device=dev)[None]
    offs = fit.get("offsets"); offs = None if offs is None else torch.as_tensor(offs, device=dev)
    from .outline import frame_focal
    # Sapiens 2 parts (when computed) are sharper than the selfie segmenter and
    # separate hair from forehead; skin near hair is skipped (hairline bleeds)
    from .sapiens import load_sapiens, HAIR_IDS, NON_BODY_IDS, CLASSES
    from .outline import SKIN_IDS, target_person
    sap = load_sapiens(subject) if (subject / "sapiens").exists() else {}
    no_tex = HAIR_IDS + NON_BODY_IDS + [CLASSES.index("Eyeglass")]

    def sapiens_skin(key):
        A, _, sseg, kp = sap[key]
        P = target_person(sseg, kp)
        sk = P & np.isin(sseg, [i for i in SKIN_IDS if i not in no_tex])
        sk = cv2.erode(sk.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        near_hair = cv2.dilate(np.isin(sseg, HAIR_IDS).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        return A, P, sk & ~near_hair

    # pass 1: per-frame skin colour (white balance / exposure reference)
    skin_med = {}
    seg_of = {}
    for vid in by_vid:
        d = np.load(obs_files[vid], allow_pickle=True)
        for j, fr in enumerate(d["frame"]):
            seg = d["seg"][j].reshape(CROP, CROP)
            img = cv2.imdecode(np.frombuffer(d["image"][j], np.uint8), cv2.IMREAD_COLOR)
            sk = np.isin(seg, [SEG_BODY_SKIN, SEG_FACE_SKIN])
            sk = cv2.erode(sk.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            if sk.sum() > 200:
                skin_med[(vid, int(fr))] = np.median(srgb_to_linear(img[sk][:, ::-1] / 255.0), 0)
            seg_of[(vid, int(fr))] = (seg, d["sq"][j])
    ref = np.median(np.stack(list(skin_med.values())), 0)
    log(f"reference skin colour (sRGB): {np.round(linear_to_srgb(ref) * 255).astype(int).tolist()}")

    # decode the needed frames once (kept JPEG-encoded); two passes run over them
    cached = []
    for vid, frames in by_vid.items():
        meta = json.loads((subject / "obs" / f"{vid}.json").read_text())
        for fr, bgr in read_frames(meta["video"], frames):
            if (vid, fr) in skin_med:
                cached.append(((vid, fr), cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]))

    def project(key, bgr):
        """Visible texels of this frame: (visible mask, on-skin mask, colour, weight)."""
        vid, fr = key
        go, pose, transl = (torch.as_tensor(x, device=dev)[None] for x in fit["frames"][f"{vid}:{fr}"])
        ex = fit.get("extra", {}).get(f"{vid}:{fr}")
        ex = None if ex is None else torch.as_tensor(ex, device=dev)[None]
        e = fit.get("expr", {}).get(f"{vid}:{fr}")
        e = None if e is None else torch.as_tensor(e, device=dev)[None].float()
        V = model(betas, go, pose.view(1, 21, 3), transl, ex, offs, expr=e).vertices[0]
        N = vertex_normals(V, faces_t)
        P = (V[tv] * tb[..., None]).sum(1)                                       # (K,3)
        Nn = F.normalize((N[tv] * tb[..., None]).sum(1), dim=-1)
        H, W = bgr.shape[:2]
        f = frame_focal(fit, f"{vid}:{fr}", (W, H))
        z = P[:, 2].clamp(min=0.05)
        u = P[:, 0] / z * f + W / 2
        v = P[:, 1] / z * f + H / 2
        facing = (Nn * F.normalize(-P, dim=-1)).sum(-1)
        inside = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1) & (facing > 0.15)
        # z-buffer at half resolution, closed with a 3x3 min filter
        s_ = 0.5
        zw, zh = int(W * s_) + 1, int(H * s_) + 1
        zi = (v * s_).long().clamp(0, zh - 1) * zw + (u * s_).long().clamp(0, zw - 1)
        zbuf = torch.full((zh * zw,), 1e9, device=dev)
        zbuf.scatter_reduce_(0, zi[inside], z[inside], "amin")
        zbuf = -F.max_pool2d(-zbuf.view(1, 1, zh, zw), 3, 1, 1).view(-1)
        vis = inside & (z <= zbuf[zi] + 0.015)
        # which visible texels land on the tracked person, and on skin (crop space)
        seg, sq = seg_of[key]
        cs = (sq[2] - sq[0]) / CROP
        cx = ((u - float(sq[0])) / cs).long()
        cy = ((v - float(sq[1])) / cs).long()
        in_crop = (cx >= 0) & (cx < CROP) & (cy >= 0) & (cy < CROP)
        lab = torch.full_like(cx, -1)
        lab[in_crop] = torch.as_tensor(seg, device=dev).long()[cy[in_crop], cx[in_crop]]
        skin_np = cv2.erode(np.isin(seg, [SEG_BODY_SKIN, SEG_FACE_SKIN]).astype(np.uint8),
                            np.ones((3, 3), np.uint8))
        on_skin = torch.zeros_like(vis)
        on_skin[in_crop] = torch.as_tensor(skin_np, device=dev, dtype=torch.bool)[cy[in_crop], cx[in_crop]]
        on_person = vis & (lab > 0)        # seen on the person (skin, clothes or hair)
        if f"{vid}:{fr}" in sap:
            A, Pm, sk = sapiens_skin(f"{vid}:{fr}")
            mx = (float(A[0, 0]) * u + float(A[0, 1]) * v + float(A[0, 2])).round().long()
            my = (float(A[1, 0]) * u + float(A[1, 1]) * v + float(A[1, 2])).round().long()
            inm = (mx >= 0) & (mx < sk.shape[1]) & (my >= 0) & (my < sk.shape[0])
            on_skin = torch.zeros_like(vis); on_person = torch.zeros_like(vis)
            on_skin[inm] = torch.as_tensor(sk, device=dev)[my[inm], mx[inm]]
            on_person[inm] = torch.as_tensor(Pm, device=dev)[my[inm], mx[inm]]
            on_person &= vis
        w = facing.clamp(min=0) ** 3 * (f / z / 800).clamp(max=4)
        ok = on_person & on_skin
        img = torch.as_tensor(bgr[..., ::-1].copy(), device=dev).float().permute(2, 0, 1)[None] / 255
        grid = torch.stack([u / (W - 1) * 2 - 1, v / (H - 1) * 2 - 1], -1)[ok].view(1, -1, 1, 2)
        col = F.grid_sample(img, grid, align_corners=True)[0, :, :, 0].T            # (k,3) sRGB
        col = torch.where(col <= 0.04045, col / 12.92, ((col + 0.055) / 1.055) ** 2.4)
        return on_person, ok, col.clamp(0, 1), w, Nn[ok]

    # ---- lighting vs. skin colour (intrinsic decomposition) -------------------
    # colour = albedo(texel) * shading(frame, normal), shading = 2nd-order spherical
    # harmonics per frame and channel. Solved by alternating least squares on a
    # subset of texels, then albedo for every texel given each frame's lighting.
    nF = len(cached)
    sub = torch.zeros(K, dtype=torch.bool, device=dev)
    sub[torch.randperm(K, device=dev)[:K // 6]] = True
    sub_id = torch.full((K,), -1, dtype=torch.long, device=dev)
    sub_id[sub] = torch.arange(int(sub.sum()), device=dev)
    seen_w = torch.zeros(K, device=dev)
    skin_w = torch.zeros(K, device=dev)
    S_t, S_f, S_c, S_y, S_w = [], [], [], [], []
    for fi, (key, buf) in enumerate(cached):
        on_person, ok, col, w, n = project(key, cv2.imdecode(buf, cv2.IMREAD_COLOR))
        seen_w[on_person] += w[on_person]
        skin_w[ok] += w[ok]
        okk = ok.nonzero()[:, 0]
        m = sub[okk]
        S_t.append(sub_id[okk[m]]); S_f.append(torch.full((int(m.sum()),), fi, device=dev))
        S_c.append(col[m]); S_y.append(sh9(n[m])); S_w.append(w[okk[m]])
    S_t, S_f, S_c, S_y, S_w = (torch.cat(x) for x in (S_t, S_f, S_c, S_y, S_w))
    # a texel is skin if it lands on skin in most of the views that saw it
    is_skin = (skin_w / seen_w.clamp(min=1e-6)) > 0.5
    keep = is_skin[sub.nonzero()[:, 0]][S_t]
    S_t, S_f, S_c, S_y, S_w = S_t[keep], S_f[keep], S_c[keep], S_y[keep], S_w[keep]
    Ks = int(sub.sum())
    alb = torch.full((Ks, 3), float(S_c.median()), device=dev)
    L = torch.zeros(nF, 9, 3, device=dev)
    rw = torch.ones_like(S_w)                           # robust weights (highlights etc.)
    for it in range(8):
        # lighting per frame: weighted least squares, 9 coefficients per channel
        AtA = torch.zeros(nF, 3, 9, 9, device=dev)
        Atb = torch.zeros(nF, 3, 9, device=dev)
        for c0 in range(0, len(S_t), 400_000):                             # bounded memory
            sl = slice(c0, c0 + 400_000)
            Ac = S_y[sl, None, :] * alb[S_t[sl]][:, :, None]                # (n,3,9)
            ww = (S_w[sl] * rw[sl])[:, None, None]
            AtA.index_add_(0, S_f[sl], (Ac[..., :, None] * Ac[..., None, :]) * ww[..., None])
            Atb.index_add_(0, S_f[sl], Ac * (S_c[sl, :, None] * ww))
        reg = torch.eye(9, device=dev) * 1e-3
        reg[0, 0] = 1e-6
        L = torch.linalg.solve(AtA + reg, Atb).permute(0, 2, 1)             # (nF,9,3)
        shade = (S_y[:, :, None] * L[S_f]).sum(1).clamp(min=0.02)           # (n,3)
        # albedo per texel
        num = torch.zeros(Ks, 3, device=dev).index_add_(0, S_t, (S_w * rw)[:, None] * S_c * shade)
        den = torch.zeros(Ks, 3, device=dev).index_add_(0, S_t, (S_w * rw)[:, None] * shade ** 2)
        alb = torch.where(den > 1e-8, num / den.clamp(min=1e-8), alb)
        # robust: samples far from albedo*shading (specular glints, mislabels) count less
        r = (torch.log(S_c + 0.01) - torch.log(alb[S_t] * shade + 0.01)).norm(dim=-1)
        rw = torch.exp(-(r / 0.3) ** 2)
        alb = alb / alb.mean()                           # fix the albedo/light scale

    # albedo for every texel given each frame's lighting, favouring sharp views
    acc_c = torch.zeros(K, 3, device=dev)
    acc_w = torch.zeros(K, device=dev)
    est = None
    for p_ in range(2):
        nc = torch.zeros(K, 3, device=dev)
        nw = torch.zeros(K, device=dev)
        for fi, (key, buf) in enumerate(cached):
            _, ok, col, w, n = project(key, cv2.imdecode(buf, cv2.IMREAD_COLOR))
            okk = ok.nonzero()[:, 0]
            sh = (sh9(n)[:, :, None] * L[fi][None]).sum(1).clamp(min=0.02)
            a_ = col / sh
            ww = w[okk] ** 2                                         # sharp, head-on views win
            if est is not None:
                r = (torch.log(a_ + 0.01) - torch.log(est[okk] + 0.01)).norm(dim=-1)
                ww = ww * torch.exp(-(r / 0.3) ** 2)
            nc.index_add_(0, okk, a_ * ww[:, None])
            nw.index_add_(0, okk, ww)
        est = nc / nw.clamp(min=1e-9)[:, None]
        acc_c, acc_w = nc, nw
    log(f"projected {nF} frames")
    # Overall colour: the lighting solve can't tell a warm light on neutral skin
    # from neutral light on warm skin, so the median skin texel is given the
    # median skin colour seen across all frames (ref), at a fixed luminance.
    good = is_skin & (acc_w > 0)
    lw = torch.tensor([0.2126, 0.7152, 0.0722], device=dev)
    ref_t = torch.as_tensor(ref, device=dev).float()
    ref_t = ref_t * (SKIN_LUMA / (ref_t * lw).sum())
    albedo = est * (ref_t / est[good].median(0).values.clamp(min=1e-4))
    # Skin hue varies little over a body; coloured spot lights don't. Limit each
    # texel's chroma (log r/g, b/g) to a small range around the median.
    lg = torch.log(albedo.clamp(min=1e-4))
    chrom = lg - lg[:, 1:2]
    med = chrom[good].median(0).values
    chrom = med + (chrom - med).clamp(-0.15, 0.15)
    albedo = torch.exp(chrom + lg[:, 1:2]).clamp(0, 1)
    acc_w = acc_w * is_skin
    acc_c = albedo * acc_w[:, None]
    ref = albedo[good].median(0).values.cpu().numpy()
    log(f"skin albedo (sRGB): {np.round(linear_to_srgb(ref) * 255).astype(int).tolist()}")

    # vertex colours from the seen texels, diffused over the mesh into unseen areas
    nV = model.v_template.shape[0]
    vc = torch.zeros(nV, 3, device=dev)
    vw = torch.zeros(nV, device=dev)
    for k in range(3):
        vc.index_add_(0, tv[:, k], acc_c * tb[:, k:k + 1])
        vw.index_add_(0, tv[:, k], acc_w * tb[:, k])
    seen = vw > 0.5
    vcol = torch.where(seen[:, None], vc / vw.clamp(min=1e-6)[:, None],
                       torch.as_tensor(ref, device=dev).float().expand(nV, 3))
    e = torch.cat([faces_t[:, [0, 1]], faces_t[:, [1, 2]], faces_t[:, [2, 0]]])
    e = torch.cat([e, e.flip(1)])
    deg = torch.zeros(nV, device=dev).index_add_(0, e[:, 0], torch.ones(len(e), device=dev))
    for _ in range(400):
        nb = torch.zeros_like(vcol).index_add_(0, e[:, 0], vcol[e[:, 1]]) / deg[:, None]
        vcol = torch.where(seen[:, None], vcol, nb)
    fill = (vcol[tv] * tb[..., None]).sum(1)
    obs_col = acc_c / acc_w.clamp(min=1e-6)[:, None]
    alpha = (acc_w / 0.3).clamp(0, 1)[:, None]          # needs a few good views
    col = alpha * obs_col + (1 - alpha) * fill

    img = np.zeros((size * size, 3), np.float32)
    img[tex_idx] = col.cpu().numpy()
    img = img.reshape(size, size, 3)
    cov = np.zeros(size * size, np.float32)
    cov[tex_idx] = alpha[:, 0].cpu().numpy()
    # bleed colours a few texels past island edges so mipmaps don't show seams
    m = valid.astype(np.float32)
    for _ in range(8):
        num = cv2.blur(img * m[..., None], (3, 3))
        den = cv2.blur(m, (3, 3))
        grow = (m == 0) & (den > 0)
        img[grow] = num[grow] / den[grow][:, None]
        m[grow] = 1
    out = subject / "export"
    out.mkdir(exist_ok=True)
    srgb = (linear_to_srgb(img) * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(out / "texture_albedo.png"), srgb[..., ::-1])
    cv2.imwrite(str(out / "texture_coverage.png"), (cov.reshape(size, size) * 255).astype(np.uint8))
    np.savez_compressed(out / "uv.npz", uv=uv.astype(np.float32))
    seen_frac = float((alpha[:, 0] > 0.5).float().mean())
    log(f"texture: {100 * seen_frac:.0f}% of the surface seen as skin; rest filled -> {out}")
    return out
