"""The body under the clothes and hair, from the clothed avatar.

Step 1: what each disc was seen as. Every training frame is drawn with blank per-disc label colours
and compared with Sapiens' labels of that frame; the gradient of that comparison gives each disc its share
of every label, weighted by how much the disc actually showed in each pixel (its blending weight). Summed
over all frames, this tells skin from clothing from hair for the whole avatar, from views where each part
was really visible. Discs drawn over background say where the avatar spills outside the person.

Step 2: the body itself, in the rest pose, after Zhang et al. 2017 ("Detailed, accurate, human shape estimation
from clothed 3D scan sequences"): discs seen as skin attract the body's surface; clothing and hair bound it from
outside (the body has to stay inside them by a small margin) and pull it only weakly, with a pull that stops
growing, so a loose garment doesn't drag the body out to it; where nothing was seen, the body model's shape and
smooth, small, left-right symmetric offsets fill in.

    python -m scan3d.underbody SUBJECT [TAG] [--check PART,PART]
`--check`: treat the seen skin of these body parts (register.PARTS names, e.g. l_farm,r_farm) as tight clothing
and report how far the estimate under it lands from the real skin: a test of the estimate where the truth is known.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .avatar import (Avatar, Carrier, align_depth, body_inputs, frame_tensors, load_avatar, quat_to_mat, run_dir,
                     turntable, warp_basis, warped)
from .mesh import preview, rest_body, vertex_normals
from .sapiens import CLASSES

# label groups for the body underneath (Sapiens 2 classes -> group)
GROUPS = ["skin", "upper clothing", "lower clothing", "shoes", "accessories", "hair", "mouth", "background"]
_GROUP_OF = {"Background": 7, "Apparel": 4, "Eyeglass": 4, "Hair": 5, "Upper_Clothing": 1, "Lower_Clothing": 2,
             "Left_Shoe": 3, "Right_Shoe": 3, "Left_Sock": 3, "Right_Sock": 3,
             "Lower_Teeth": 6, "Upper_Teeth": 6, "Tongue": 6}
GROUP_OF = torch.tensor([_GROUP_OF.get(c, 0) for c in CLASSES])          # everything else is skin
GROUP_RGB = torch.tensor([[0.93, 0.72, 0.60], [0.25, 0.45, 0.85], [0.15, 0.20, 0.45], [0.35, 0.25, 0.15],
                          [0.95, 0.80, 0.10], [0.45, 0.25, 0.10], [0.85, 0.10, 0.30], [0.10, 0.90, 0.20]])


def disc_labels(subject: Path, tag=None, log=print):
    """(discs, groups) visibility-weighted pixel counts of each label group, over all training frames, and (discs,)
    which side of each disc the cameras saw: + where it was its normal's side (rest-pose normal, quaternion's third
    axis), weighted the same way. The side that was seen is the outside."""
    dev = "cuda"
    fit, model, car, av, res = load_avatar(subject, dev, tag)
    data = torch.load(subject / "avatar" / "data.pt", weights_only=False)
    align_depth(data, fit, model, lambda *a: None)
    h, w = data["size"]
    from gsplat import rasterization_2dgs
    p = av.params
    sc, op = torch.exp(p["scales"]).detach(), torch.sigmoid(p["opacities"]).detach()
    view = torch.eye(4, device=dev)[None]
    W_warp = warp_basis(car, res["warp"].shape[1])[0] if "warp" in res else None
    group_of = GROUP_OF.to(dev)
    G = len(GROUPS)
    votes = torch.zeros(len(p["means"]), G, device=dev)
    side = torch.zeros(len(p["means"]), device=dev)
    t0 = time.time()
    for i, key in enumerate(res["train"]):
        fr = data["frames"].get(key)
        if fr is None:
            continue
        t = frame_tensors(fr, dev)
        go, pose, tr, ex, e = body_inputs(fit, key, dev)
        with torch.no_grad():
            b = car.body(go + res["d_go"][i].to(dev), pose + res["d_pose"][i].to(dev),
                         tr + res["d_tr"][i].to(dev), ex + res["d_ex"][i].to(dev), e)
            if W_warp is not None:
                b = warped(b, W_warp, res["warp"][i].to(dev))
            x, q = av.place(car, b)
        target = F.one_hot(group_of[t["seg"]], G).float() * t["valid"][..., None]
        col = torch.zeros(len(x), G, device=dev, requires_grad=True)
        out = rasterization_2dgs(x.detach(), q.detach(), sc, op, col[None], view, t["K"][None], w, h,
                                 render_mode="RGB")
        (out[0][0] * target).sum().backward()
        votes += col.grad
        n_cam = quat_to_mat(q.detach())[:, :, 2]
        side += col.grad.sum(1) * torch.sign((n_cam * -x.detach()).sum(-1))     # camera at the origin
    log(f"underbody: labels from {len(res['train'])} frames in {time.time() - t0:.0f}s")
    return votes, side, fit, car, av


def label_report(votes, log=print):
    """Shares of discs by their main label, and how sure the labels are."""
    seen = votes.sum(1)
    top = votes.argmax(1)
    conf = votes.max(1).values / seen.clamp(min=1e-9)
    ok = seen > 1.0             # discs that covered at least about one pixel's worth over all frames
    log(f"underbody: {int(ok.sum())} of {len(votes)} discs seen ({100 * float(ok.float().mean()):.0f}%)")
    for g, name in enumerate(GROUPS):
        m = ok & (top == g)
        if m.any():
            log(f"  {name:15s} {int(m.sum()):7d} discs, label agreement {100 * float(conf[m].median()):.0f}% (median)")


def label_picture(folder: Path, votes, fit, car, av, log=print):
    """The avatar coloured by each disc's main label, all round (unseen discs grey)."""
    seen = votes.sum(1) > 1.0
    rgb = GROUP_RGB.to(votes.device)[votes.argmax(1)]
    rgb[~seen] = 0.6
    shown = Avatar.__new__(Avatar)
    shown.params = torch.nn.ParameterDict({k: v for k, v in av.params.items()})
    shown.params["colors"] = torch.nn.Parameter(rgb.clamp(0.01, 0.99).logit())
    shown.nn, shown.blend, shown.part = av.nn, av.blend, av.part
    folder.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        turntable(folder, fit, car, shown, lambda *a: None)
    p = folder / "labels.jpg"
    (folder / "turntable.jpg").replace(p)
    log(f"underbody: labels all round ({', '.join(GROUPS)}; grey: never seen): {p}")


def run_labels(subject: Path, tag=None, log=print):
    votes, side, fit, car, av = disc_labels(subject, tag, log)
    folder = run_dir(subject, tag)
    torch.save(dict(votes=votes.cpu(), side=side.cpu(), groups=GROUPS), folder / "labels.pt")
    label_report(votes, log)
    seen = votes.sum(1) > 1.0
    log(f"underbody: seen discs whose normal points to the side seen: {100 * float((side[seen] > 0).float().mean()):.0f}%")
    label_picture(folder / "underbody", votes, fit, car, av, log)
    return votes, side


# ------------------------------------------------------------------ step 2: the body
MARGIN_MM = [0, 2, 4, 5, 2, 3, 0, 0]       # least gap between the body and each group's surface (by GROUPS)
GAP_MM = [0, 3, 8, 8, 3, 0, 0, 0]          # the gap each group's weak pull aims for
W_FIT = [0, 1.0, 0.3, 0.3, 0.3, 0, 0, 0]   # how hard each group pulls (hair only bounds; loose garments barely pull)
SIGMA_SKIN, SIGMA_FIT = 7.0, 10.0          # mm: past these, a disc's pull stops growing (robust to stray discs)
LAMBDA = dict(skin=100.0, out=100.0, fit=3.0, beta=1.0, lap=50.0, off=1.0, sym=5.0)
INSIDE_MM = 10.0    # clothing discs this far inside the registered body are its inside (a collar, a sleeve's lining)
MIN_OPACITY, MIN_AGREE = 0.5, 0.5


def gm(r, s):
    """Geman-McClure: r^2 near zero, levelling off at s^2."""
    r2 = r * r
    return s * s * r2 / (r2 + s * s)


def nearest(a, b, k=1, elems=2e7):
    """The k nearest rows of b to each row of a: (index, distance), in blocks of at most `elems` distances."""
    step = max(1, int(elems // max(len(b), 1)))
    ii, dd = [], []
    for i in range(0, len(a), step):
        d, j = torch.cdist(a[i:i + step], b).topk(k, largest=False)
        ii.append(j); dd.append(d)
    return torch.cat(ii), torch.cat(dd)


def adjacency(faces, n, dev):
    f = torch.as_tensor(np.asarray(faces), device=dev)
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = torch.unique(torch.cat([e, e.flip(1)]), dim=0)
    A = torch.sparse_coo_tensor(e.T, torch.ones(len(e), device=dev), (n, n)).coalesce()
    return A, torch.sparse.sum(A, 1).to_dense()


def mirror_map(v):
    """Each vertex's mirror image across x = 0 (nearest vertex)."""
    m = v.clone()
    m[:, 0] = -m[:, 0]
    return nearest(m, v)[0][:, 0]


def bone_points(model, V, X):
    """The nearest point of the skeleton (the body's bones, for rest vertices V) to each point of X: what "outward"
    means for a disc, also for thin parts (an ear, a finger) where the nearest body vertex's normal can face
    anywhere."""
    J = model.J_regressor @ V
    par = torch.as_tensor(model.parents[1:], device=V.device)
    a, b = J[par], J[1:]                                  # one bone per joint, from its parent
    best = torch.full((len(X),), float("inf"), device=V.device)
    P = torch.zeros_like(X)
    for i in range(len(a)):
        ab = b[i] - a[i]
        t = (((X - a[i]) @ ab) / (ab @ ab).clamp(min=1e-12)).clamp(0, 1)
        q = a[i] + t[:, None] * ab
        d = (X - q).norm(dim=-1)
        m = d < best
        best = torch.where(m, d, best)
        P[m] = q[m]
    return P


def fit_underbody(model, betas0, offs0, X, N, group, held=None, steps=(300, 600), every=50, log=print, oriented=True):
    """The body under the clothes. X (n,3): disc centres in the rest pose; N (n,3): their outward normals (the side
    the cameras saw; with oriented=False, either side, and "outward" is taken as away from the nearest bone, which
    is wrong near short bones: the face's, the toes'); group (n,): GROUPS index, -1 to leave a disc out. betas0 (1,nb), offs0 (V,3) or None: the registered body,
    which was fitted to the clothed person. held (n,) bool: skin discs to treat as tight clothing (a check).
    Returns betas, offsets (V,3) and a report."""
    dev = X.device
    faces = torch.as_tensor(np.asarray(model.faces), device=dev)
    offs0 = torch.zeros_like(model.v_template) if offs0 is None else offs0
    V0 = model.shaped(betas0)[0][0] + offs0
    keep = group >= 0
    X, N, group = X[keep], N[keep], group[keep]
    held = torch.zeros_like(group, dtype=torch.bool) if held is None else held[keep]
    g = group.clone()
    g[held] = GROUPS.index("upper clothing")              # judged as tight clothing
    vi = nearest(X, V0)[0][:, 0]
    P = bone_points(model, V0, X)
    if not oriented:
        N = torch.where(((N * (X - P)).sum(-1) < 0)[:, None], -N, N)     # normals point away from the bones
    s0 = (X - P).norm(dim=-1) - (V0[vi] - P).norm(dim=-1)            # how far out from the registered body
    lining = (g != 0) & (s0 * 1000 < -INSIDE_MM)
    X, N, g, held = X[~lining], N[~lining], g[~lining], held[~lining]
    margin = torch.tensor(MARGIN_MM, device=dev, dtype=torch.float32)[g]
    gap = torch.tensor(GAP_MM, device=dev, dtype=torch.float32)[g]
    wfit = torch.tensor(W_FIT, device=dev)[g]
    skin, cloth = g == 0, wfit > 0
    Xs, Xc, wc, gc = X[skin], X[cloth], wfit[cloth], gap[cloth]
    log(f"underbody: {int(skin.sum())} skin discs, {int(cloth.sum())} clothing discs that pull, "
        f"{len(X)} that bound the body ({int(lining.sum())} inner-side discs left out)")

    # how much of what lies over each vertex (the discs it is nearest to) was seen as skin; vertices no disc is
    # nearest to take their neighbours'. Left-right symmetry is asked for only where skin wasn't seen.
    A, deg = adjacency(model.faces, len(V0), dev)
    di = nearest(X, V0)[0][:, 0]
    cnt = torch.zeros(len(V0), device=dev).index_add_(0, di, torch.ones(len(X), device=dev))
    sw = torch.zeros(len(V0), device=dev).index_add_(0, di, skin.float()) / cnt.clamp(min=1)
    known = cnt > 0
    for _ in range(20):
        nb = torch.sparse.mm(A, torch.stack([sw * known, known.float()], 1))
        sw = torch.where(known, sw, nb[:, 0] / nb[:, 1].clamp(min=1e-9))
        known = known | (nb[:, 1] > 0)
    mir = mirror_map(model.v_template)
    flip = torch.tensor([-1.0, 1, 1], device=dev)
    beta = torch.nn.Parameter(betas0.clone())
    # the shape first (no offsets: the registration's were fitted to the clothes and hair), then, with the shape
    # held, smooth offsets for what the shape can't reach (seen skin pulls them; elsewhere they stay small)
    D = torch.nn.Parameter(torch.zeros_like(V0) * 1000)    # mm
    o_b, o_d = torch.optim.Adam([beta], lr=0.02), torch.optim.Adam([D], lr=0.2)
    total = steps[0] + steps[1]
    t0 = time.time()
    for it in range(total):
        second = it >= steps[0]
        V = model.shaped(beta)[0][0] + D / 1000
        if it % every == 0:      # correspondences (each disc's nearest body vertex), found again as the body moves
            with torch.no_grad():
                di = nearest(X, V)[0][:, 0]
                si, ci = di[skin], di[cloth]
        nrm = vertex_normals(V.detach(), faces)
        e = {}
        e["skin"] = gm(((Xs - V[si]) * nrm[si]).sum(-1) * 1000, SIGMA_SKIN).mean()
        # each disc keeps its nearest body vertex on its inner side (pairing discs to vertices this way round
        # keeps thin parts right: a vertex behind an ear is not the ear's back's nearest vertex)
        sd = ((V[di] - X) * N).sum(-1) * 1000                  # mm, + = the body is outside the disc
        e["out"] = (F.relu(sd + margin) ** 2).mean()
        dc = ((Xc - V[ci]) * nrm[ci]).sum(-1) * 1000 - gc
        e["fit"] = (wc * gm(dc, SIGMA_FIT)).sum() / wc.sum().clamp(min=1e-9)
        e["beta"] = (beta ** 2).sum()
        if second:
            decay = 4.0 - 3.0 * (it - steps[0]) / max(steps[1] - 1, 1)             # stiff first, then looser
            L = D - torch.sparse.mm(A, D) / deg[:, None]
            e["lap"] = decay * (L ** 2).sum(-1).mean()
            e["off"] = (D ** 2).sum(-1).mean()
            e["sym"] = (((D - D[mir] * flip) ** 2).sum(-1) * (1 - sw)).mean()     # only where skin wasn't seen
        loss = sum(LAMBDA[k] * v for k, v in e.items())
        o_b.zero_grad(); o_d.zero_grad()
        loss.backward()
        if second:
            o_d.step()
        else:
            o_b.step()
        if (it + 1) % 150 == 0 or it + 1 == total:
            log(f"underbody: step {it + 1}/{total} " + ", ".join(f"{k} {v.item():.3g}" for k, v in e.items()))
    with torch.no_grad():
        V = model.shaped(beta)[0][0] + D / 1000
        nrm = vertex_normals(V, faces)
        di = nearest(X, V)[0][:, 0]
        sd = ((V[di] - X) * N).sum(-1) * 1000
        rep = {"seconds": time.time() - t0}
        ds = ((Xs - V[di[skin]]) * nrm[di[skin]]).sum(-1) * 1000
        rep["skin_rms_mm"] = float(ds.pow(2).mean().sqrt()) if len(ds) else float("nan")
        rep["skin_median_mm"] = float(ds.abs().median()) if len(ds) else float("nan")
        nonskin = ~skin
        rep["outside_share"] = float((sd[nonskin] > 0.5).float().mean()) if nonskin.any() else 0.0
        rep["outside_mean_mm"] = float(sd[nonskin].clamp(min=0).mean()) if nonskin.any() else 0.0
        if held.any():
            Xh = X[held]
            hi = nearest(Xh, V)[0][:, 0]
            dh = ((Xh - V[hi]) * nrm[hi]).sum(-1) * 1000          # + = the real skin is outside the estimate
            rep["check_mean_mm"] = float(dh.mean())
            rep["check_rms_mm"] = float(dh.pow(2).mean().sqrt())
    log("underbody: " + ", ".join(f"{k} {v:.3g}" for k, v in rep.items()))
    return beta.detach(), D.detach() / 1000, rep, sw


def body_preview(path: Path, model, betas, offs, sw, per_face=24, log=print):
    """The estimated body in the A pose, all round: skin colour where its skin was seen, blue-grey where it's an
    estimate under clothing or hair."""
    car = Carrier(model, betas, offs)
    b = rest_body(car)
    V, f = b["V"], torch.as_tensor(np.asarray(model.faces), device=betas.device)
    g = torch.Generator(device="cpu").manual_seed(0)
    w = torch.rand(len(f), per_face, 3, generator=g).to(V.device)
    w = w / w.sum(-1, keepdim=True)
    P = (V[f][:, None] * w[..., None]).sum(2).reshape(-1, 3)
    n = vertex_normals(V, f)
    Pn = F.normalize((n[f][:, None] * w[..., None]).sum(2).reshape(-1, 3), dim=-1)
    c = (sw[f][:, None] * w).sum(-1).reshape(-1, 1)
    col = c * torch.tensor([0.93, 0.72, 0.60], device=V.device) + (1 - c) * torch.tensor([0.55, 0.62, 0.75],
                                                                                         device=V.device)
    preview(P, col, Pn, path)
    log(f"underbody: the body all round (skin colour: seen skin; blue-grey: estimated): {path}")


def save_obj(path: Path, V, faces):
    with open(path, "w") as fh:
        fh.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in V.tolist()))
        fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in np.asarray(faces).tolist()))


def run_underbody(subject: Path, tag=None, check=(), log=print):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    folder = run_dir(subject, tag)
    lab = folder / "labels.pt"
    got = torch.load(lab) if lab.exists() else {}
    votes, side = (got["votes"].to(dev), got["side"].to(dev)) if "side" in got else run_labels(subject, tag, log)
    fit, model, car, av, res = load_avatar(subject, dev, tag)
    p = av.params
    X = p["means"].detach()
    N = quat_to_mat(p["quats"].detach())[:, :, 2] * torch.where(side < 0, -1.0, 1.0)[:, None]   # the side seen
    op = torch.sigmoid(p["opacities"].detach()).reshape(-1)
    seen = votes.sum(1)
    top = votes.argmax(1)
    agree = votes.max(1).values / seen.clamp(min=1e-9)
    group = top.clone()
    group[(seen <= 1.0) | (op < MIN_OPACITY) | (agree < MIN_AGREE) | (top >= GROUPS.index("mouth"))] = -1
    held = None
    if check:
        from .register import PARTS
        ids = torch.tensor([list(PARTS).index(c) for c in check], device=dev)
        held = (group == 0) & torch.isin(car.vpart[av.nn[0][:, 0]], ids)
        log(f"underbody: checking with the skin of {', '.join(check)} ({int(held.sum())} discs) taken as clothing")
    betas, offs, rep, sw = fit_underbody(model, car.betas, car.offsets, X, N, group, held, log=log)
    out = folder / "underbody"
    out.mkdir(parents=True, exist_ok=True)
    name = "body" + ("_check_" + "_".join(check) if check else "")
    torch.save(dict(betas=betas.cpu(), offsets=offs.cpu(), report=rep, check=list(check)), out / f"{name}.pt")
    save_obj(out / f"{name}_rest.obj", rest_body(Carrier(model, betas, offs))["V"], model.faces)
    from .glb import body_model_glb   # for Blender: skeleton, skinning weights, expressions as shape keys
    body_model_glb(out / f"{name}.glb", model, betas.detach().cpu().numpy(), offs.detach().cpu().numpy())
    log(f"underbody: {out / (name + '.glb')} (opens in Blender with its skeleton)")
    body_preview(out / f"{name}.jpg", model, betas, offs, sw, log=log)
    return rep


if __name__ == "__main__":
    import argparse
    from .paths import subject_dir
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("tag", nargs="?")
    ap.add_argument("--labels-only", action="store_true")
    ap.add_argument("--check", default="", help="body parts whose seen skin is taken as clothing, e.g. l_farm,r_farm")
    a = ap.parse_args()
    if a.labels_only:
        run_labels(subject_dir(a.subject), a.tag)
    else:
        run_underbody(subject_dir(a.subject), a.tag, tuple(c for c in a.check.split(",") if c))
