"""Surface shape from Sapiens 2 normals, fused over every frame in the T-pose.

The fitted SMPL-X body is used as a skeleton and a starting surface only. For each
frame its posed surface is projected into the Sapiens maps; every visible point
reads the measured surface normal and body-part label there. Through the pose of
the triangle it lies on, the measured normal is turned back into the T-pose, so
all frames of all videos add evidence to the same surface. Close views and views
facing the camera count more; frames whose overall normals disagree with the fit
(bad alignment, cross-dissolves) count less.

Then the T-pose surface is solved so its triangle normals match the fused ones:
bare skin pulls fully, clothing weakly (a tight top still shows the chest), hair
and the scalp hardly at all (the skull shape stays SMPL-X's). Displacements are
kept smooth by a Laplacian, so no single noisy view can fold the surface.

Normals fix the surface's shape, not its overall size: size still comes from the
SMPL-X fit (betas, height).
"""
from __future__ import annotations

import itertools
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .body_model import J, SMPLXLite
from .detail import adjacency, smooth
from .paths import smplx_path
from .sapiens import CLOTH_IDS, HAIR_IDS, NON_BODY_IDS, load_sapiens

BARY = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [2, 2, 1], [2, 1, 2], [1, 2, 2]], np.float32)
BARY /= BARY.sum(1, keepdims=True)
W_CLASS = {"skin": 1.0, "cloth": 0.3, "hair": 0.0}
SCALP_W = 0.1
FRAME_SIGMA_DEG = 35.0


def face_frames(V, faces):
    """(B,F,3,3) orthonormal frame per triangle: columns edge, in-plane normal, normal."""
    a, b, c = V[:, faces[:, 0]], V[:, faces[:, 1]], V[:, faces[:, 2]]
    e = F.normalize(b - a, dim=-1)
    n = F.normalize(torch.cross(b - a, c - a, dim=-1), dim=-1)
    return torch.stack([e, torch.cross(n, e, dim=-1), n], -1)


def face_normals(V, faces):
    a, b, c = V[..., faces[:, 0], :], V[..., faces[:, 1], :], V[..., faces[:, 2], :]
    return F.normalize(torch.cross(b - a, c - a, dim=-1), dim=-1)


def signed_perms(dev):
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product([1, -1], repeat=3):
            M = torch.zeros(3, 3, device=dev)
            for i in range(3):
                M[i, p[i]] = s[i]
            out.append(M)
    return out


@torch.no_grad()
def gather(subject: Path, fit, model, log=print, probe=None):
    """Fuse per-frame Sapiens normals/labels onto the T-pose triangles."""
    dev = model.v_template.device
    sap = load_sapiens(subject)
    faces = torch.as_tensor(model.faces, device=dev, dtype=torch.long)
    nF = faces.shape[0]
    bary = torch.as_tensor(BARY, device=dev)
    S = len(BARY)
    sfid = torch.arange(nF, device=dev).repeat_interleave(S)               # sample -> face
    sbar = bary.repeat(nF, 1)
    betas = torch.as_tensor(fit["betas"], device=dev)[None]
    offs = fit.get("offsets")
    offs = None if offs is None else torch.as_tensor(offs, device=dev)
    v_rest = model.shaped(betas)[0] + (0 if offs is None else offs)
    R_rest = face_frames(v_rest, faces)[0]                                 # (F,3,3)

    import json
    sizes = {}
    for f in (subject / "obs").glob("*.npz"):
        sizes[f.stem] = np.load(f, allow_pickle=True)["size"]
    used = fit.get("used")
    keys = [k for i, k in enumerate(fit["frames"]) if (used is None or bool(used[i])) and k in sap]
    from .outline import frame_focal

    def frame_samples(key):
        go, pose, transl = (torch.as_tensor(x, device=dev)[None] for x in fit["frames"][key])
        ex = fit.get("extra", {}).get(key)
        ex = None if ex is None else torch.as_tensor(ex, device=dev)[None]
        V = model(betas, go, pose.view(1, 21, 3), transl, ex, offs).vertices[0]
        P = (V[faces[sfid]] * sbar[..., None]).sum(1)                      # (K,3) camera frame
        Nf = face_normals(V, faces)                                        # (F,3)
        Wd, Hd = (float(x) for x in sizes[key.rsplit(":", 1)[0]])
        f = frame_focal(fit, key, (Wd, Hd))
        z = P[:, 2].clamp(min=0.05)
        u = P[:, 0] / z * f + Wd / 2
        v = P[:, 1] / z * f + Hd / 2
        A, nmap, seg, _ = sap[key]
        h, w = seg.shape
        mx = A[0, 0] * u + A[0, 1] * v + A[0, 2]
        my = A[1, 0] * u + A[1, 1] * v + A[1, 2]
        n_s = Nf[sfid]
        facing = (n_s * F.normalize(-P, dim=-1)).sum(-1)
        ins = (mx >= 0) & (mx < w - 1) & (my >= 0) & (my < h - 1) & (facing > 0.2)
        xi, yi = mx.long().clamp(0, w - 1), my.long().clamp(0, h - 1)
        zi = yi * w + xi
        zbuf = torch.full((h * w,), 1e9, device=dev)
        zbuf.scatter_reduce_(0, zi[ins], z[ins], "amin")
        zbuf = -F.max_pool2d(-zbuf.view(1, 1, h, w), 3, 1, 1).view(-1)
        vis = ins & (z <= zbuf[zi] + 0.015)
        fg = cv2.erode((seg > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
        lab = torch.as_tensor(seg, device=dev).long()[yi, xi]
        vis &= torch.as_tensor(fg, device=dev, dtype=torch.bool)[yi, xi]
        nm = torch.as_tensor(nmap, device=dev)[yi, xi]                     # (K,3) raw Sapiens
        res = (f / z / 800).clamp(max=4)
        return vis, nm, n_s, lab, facing, res, V

    # 1) which axes the Sapiens normals use, against the fitted surface (skin only)
    perms = signed_perms(dev)
    score = torch.zeros(len(perms), device=dev)
    skin_lab = lambda lab: (lab > 0) & ~torch.isin(lab, torch.tensor(CLOTH_IDS + HAIR_IDS + NON_BODY_IDS, device=dev))
    for key in keys[:: max(1, len(keys) // 25)]:
        vis, nm, n_s, lab, *_ = frame_samples(key)
        m = vis & skin_lab(lab)
        for i, M in enumerate(perms):
            score[i] += ((nm[m] @ M.T) * n_s[m]).sum(-1).clamp(-1, 1).mean()
    best = int(score.argmax())
    Mcal = perms[best]
    log(f"fuse: Sapiens normal axes -> camera: {Mcal.cpu().numpy().astype(int).tolist()} "
        f"(mean cos {float(score[best]) / len(keys[:: max(1, len(keys) // 25)]):.2f}; "
        f"next best {float(score.sort().values[-2]) / len(keys[:: max(1, len(keys) // 25)]):.2f})")

    # 2) fuse
    acc = torch.zeros(nF, 3, device=dev)
    wsum = torch.zeros(nF, device=dev)
    cls = torch.zeros(nF, 3, device=dev)                                   # skin, cloth, hair
    seen_frames = torch.zeros(nF, device=dev)
    frame_q = {}
    for key in keys:
        vis, nm, n_s, lab, facing, res, V = frame_samples(key)
        nc = nm @ Mcal.T                                                   # camera frame
        if probe is not None:
            probe(key, vis, nc, n_s, lab, sfid)
        ang = torch.rad2deg(torch.acos((nc[vis & skin_lab(lab)] * n_s[vis & skin_lab(lab)]).sum(-1).clamp(-1, 1)))
        med = float(ang.median()) if len(ang) > 50 else 90.0
        q = float(np.exp(-(med / FRAME_SIGMA_DEG) ** 2))
        frame_q[key] = (med, q)
        if q < 0.05:
            continue
        R_pose = face_frames(V[None], faces)[0]                            # (F,3,3)
        Rf = R_pose @ R_rest.transpose(1, 2)                               # rest -> posed, per face
        fid = sfid[vis]
        n_rest = torch.einsum("kji,kj->ki", Rf[fid], nc[vis])              # R^T n
        wt = q * facing[vis].clamp(min=0) ** 2 * res[vis]
        acc.index_add_(0, fid, n_rest * wt[:, None])
        wsum.index_add_(0, fid, wt)
        l = lab[vis]
        c = torch.stack([skin_lab(l), torch.isin(l, torch.tensor(CLOTH_IDS, device=dev)),
                         torch.isin(l, torch.tensor(HAIR_IDS, device=dev))], -1).float()
        cls.index_add_(0, fid, c * wt[:, None])
        seen = torch.zeros(nF, device=dev); seen[fid] = 1; seen_frames += seen
    meds = np.array([v[0] for v in frame_q.values()])
    log(f"fuse: {len(keys)} frames; normal disagreement with the fit per frame: median "
        f"{np.median(meds):.0f} deg, worst {meds.max():.0f}; {sum(v[1] < 0.05 for v in frame_q.values())} frames dropped")
    agree = acc.norm(dim=-1) / wsum.clamp(min=1e-9)                        # 1 = all views agree
    target = F.normalize(acc, dim=-1)
    cls = cls / wsum.clamp(min=1e-9)[:, None]
    return dict(target=target, wsum=wsum, agree=agree, cls=cls, seen=seen_frames, v_rest=v_rest[0],
                frame_q=frame_q, calib=Mcal.cpu().numpy())


def solve(model, ev, iters=800, log=print):
    dev = model.v_template.device
    faces = torch.as_tensor(model.faces, device=dev, dtype=torch.long)
    v0 = ev["v_rest"]
    nV = v0.shape[0]
    W = model.weights
    A = adjacency(model.faces, nV, dev)
    # per-face weight: evidence amount x agreement x what the surface is
    amount = (ev["wsum"] / ev["wsum"][ev["wsum"] > 0].median()).clamp(max=1)
    kind = ev["cls"] @ torch.tensor([W_CLASS["skin"], W_CLASS["cloth"], W_CLASS["hair"]], device=dev)
    vw = lambda j: W[:, j].sum(1) if isinstance(j, list) else W[:, j]
    _, j_rest = model.shaped(torch.zeros(1, model.shapedirs.shape[-1], device=dev))
    head = vw([J["head"], 22]) > 0.5
    eye_y = float(j_rest[0, 23:25, 1].mean())
    scalp_v = head & ((v0[:, 1] > eye_y + 0.035) | (v0[:, 2] < float(j_rest[0, J["head"], 2]) - 0.02))
    scalp_f = scalp_v[faces].float().mean(1) > 0.5
    kind = torch.where(scalp_f, kind.clamp(max=SCALP_W), kind)
    hands = vw([J["left_wrist"], J["right_wrist"]] + list(range(25, 55))) > 0.3
    eyes = vw([23, 24]) > 0.5
    fw = amount * ev["agree"] ** 2 * kind
    fw[hands[faces].any(1) | eyes[faces].any(1)] = 0
    free = (~hands & ~eyes).float()
    mask = (smooth(A, free, 4) * free)[:, None]
    # eyeballs follow the lids around them
    from scipy.spatial import cKDTree
    eid = eyes.nonzero()[:, 0]
    other = (~eyes & head).nonzero()[:, 0]
    _, nn = cKDTree(v0[other].cpu().numpy()).query(v0[eid].cpu().numpy(), k=40)
    nn = other[torch.as_tensor(nn, device=dev)]
    log(f"solve: {int((fw > 0.05).sum())} of {len(fw)} triangles with usable evidence "
        f"(skin-weighted {float((ev['cls'][:, 0] > 0.5).float().mean()) * 100:.0f}%)")

    D = torch.zeros(nV, 3, device=dev, requires_grad=True)
    opt = torch.optim.Adam([D], lr=3e-4)
    t = ev["target"]
    lap0 = v0 - smooth(A, v0, 1)

    def shape():
        d = D * mask
        d = d.index_put((eid,), d[nn].mean(1))
        return d

    for it in range(iters):
        d = shape()
        V = v0 + d
        n = face_normals(V, faces)
        e_n = (fw * (1 - (n * t).sum(-1))).sum() / fw.sum()
        lap = (V - smooth(A, V, 1)) - lap0
        e_l = (lap ** 2).sum(-1).mean() / 0.0005 ** 2
        e_a = (d ** 2).sum(-1).mean() / 0.02 ** 2
        loss = 100 * e_n + 1.0 * e_l + 0.05 * e_a
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 200 == 0 or it == iters - 1:
            with torch.no_grad():
                ang = torch.rad2deg(torch.acos((n * t).sum(-1).clamp(-1, 1)))
                good = fw > 0.05
                log(f"  solve {it:4d}  normals {float(e_n):.4f}  lap {float(e_l):.3f}  size {float(e_a):.3f}  "
                    f"median angle on evidence {float(ang[good].median()):.1f} deg  "
                    f"|d| mean {float(d.norm(dim=-1).mean()) * 100:.2f} cm max {float(d.norm(dim=-1).max()) * 100:.1f} cm")
    return shape().detach(), fw.detach()


def run_fuse(subject: Path, iters=800, fit_name="fit_registered.pt", log=print):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fit = torch.load(subject / fit_name, weights_only=False)
    fit.pop("offsets", None)
    model = SMPLXLite(smplx_path(fit["gender"]), num_betas=len(fit["betas"]), device=dev)
    ev = gather(subject, fit, model, log)
    d, fw = solve(model, ev, iters, log)
    fit["offsets"] = d.cpu().numpy().astype(np.float32)
    fit["fuse"] = {"face_weight": fw.cpu().numpy(), "agree": ev["agree"].cpu().numpy(),
                   "cls": ev["cls"].cpu().numpy(), "calib": ev["calib"],
                   "frame_q": ev["frame_q"]}
    torch.save(fit, subject / "fit_fused.pt")
    log(f"fuse: saved shape detail to {subject / 'fit_fused.pt'} (prototype; fit.pt unchanged)")
