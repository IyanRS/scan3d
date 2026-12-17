"""Step 3: the person's own body shape, fitted to every frame at once.

Registration lines each frame's pose up with a fixed body. Here the body itself
is fitted to all frames together, with the same measurements (keypoints, face
landmarks, part labels, normals, skin outline, person outline):

* identity  - SMPL-X shape (betas) plus a smooth displacement of every vertex
              along its normal, shared by all frames: what stays the same about
              the person from shot to shot
* per frame - pose and expression keep adjusting, since a new shape changes
              how each frame lines up

Guards against fitting noise rather than the person:
* displacements are smooth (diffused over the mesh: a few cm on the body, finer
  on the face where vertices are denser), small, and nearly left-right
  symmetric; eyeballs never move
* under clothing only the outline limits the body (it must stay inside the
  person) and clothing normals barely count, so folds don't get baked in
* every HOLDOUT-th frame is kept out of the fit; after it, poses of all frames
  are registered again with the new shape and held-out frames are scored apart,
  which shows whether the shape generalises or only memorised the fitted frames

Per-frame changes of the shape itself (muscles, breathing) are a later layer.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch

from .body_model import J, SMPLXLite
from .detail import adjacency, smooth, vertex_normals
from .paths import smplx_path
from .register import Context, batch_losses, new_params, prepare, register, store, total_loss

HOLDOUT = 5            # every 5th frame is kept out of the shape fit, to test it
CHUNK = 12
EPOCHS = 60
SMOOTH_K = 12          # diffusion steps on the displacement field
LR_SHAPE, LR_DISP, LR_FRAME = 0.02, 0.003, 0.005
BETA_W = 0.002         # pull of betas toward the starting fit (units: SMPL-X std)
DISP_SIGMA = 0.015     # m, typical displacement size
DISP_W = 0.02
LAP_SIGMA = 0.0015     # m, roughness allowed between neighbouring vertices
LAP_W = 0.02
SYM_SIGMA = 0.004      # m, left-right difference allowed
SYM_W = 0.02
MAX_DISP = 0.03        # m, hard limit on the displacement (soft, via tanh)
MAX_DISP_HEAD = 0.008  # head and neck: the outline mixes in hair, beard, open mouths and the throat:
                       # its shape comes from face landmarks, normals and betas, not displacement
SHAPE_INSIDE_W = 8.0   # the shared body must not swell past the person in any frame
HAND_JOINTS = [J["left_wrist"], J["right_wrist"]] + list(range(25, 55))


def mirror_map(v: np.ndarray) -> np.ndarray:
    """Index of each vertex's mirror image across x = 0 (SMPL-X is symmetric)."""
    from scipy.spatial import cKDTree
    m = v.copy(); m[:, 0] *= -1
    return cKDTree(v).query(m)[1]


def split(keys, holdout=HOLDOUT):
    test = keys[holdout // 2::holdout]
    return [k for k in keys if k not in test], test


def fit_shape(subject: Path, fit, model, epochs=EPOCHS, log=print):
    ctx = Context(subject, fit, model)
    dev = ctx.dev
    train, test = split(ctx.keys())
    rng = np.random.default_rng(0)
    batches = [prepare(ctx, train[i:i + CHUNK], rng, cloth_normal_w=0.1) for i in range(0, len(train), CHUNK)]
    # finger poses aren't fitted (hands stay open and flat), so the shape must not try to cover hand skin
    from .register import C
    hand_cls = torch.tensor([C["Left_Hand"], C["Right_Hand"]], device=dev)
    for q in batches:
        q["sk_ok"] = q["sk_ok"] * ~torch.isin(q["sk_cls"], hand_cls)
    prms = [new_params(q) for q in batches]
    fopts = [torch.optim.Adam(list(p.values()), lr=LR_FRAME) for p in prms]
    log(f"shape: fitting to {len(train)} frames, {len(test)} held out")

    nv = model.v_template.shape[0]
    A = adjacency(model.faces, nv, dev)
    faces_t = torch.as_tensor(model.faces, device=dev, dtype=torch.long)
    mir = torch.as_tensor(mirror_map(model.v_template.cpu().numpy()), device=dev)
    W = model.weights
    # eyeballs never move; hands keep the template shape (fading in over a few cm above the wrist)
    fixed = ((W[:, J["left_eye"]] + W[:, J["right_eye"]]) > 0.5).float()
    hand = (W[:, HAND_JOINTS].sum(1) > 0.3).float()
    head = (W[:, [J["head"], J["jaw"], J["neck"]]].sum(1) > 0.5).float()   # neck: skinning of thrown-back heads
    cap = (MAX_DISP + (MAX_DISP_HEAD - MAX_DISP) * smooth(A, head, 6).clamp(0, 1))[:, None]
    keep = ((1 - fixed) * (1 - smooth(A, hand, 6).clamp(0, 1) * 1.0).clamp(0, 1) * (1 - hand))[:, None]
    betas0 = torch.as_tensor(fit["betas"], device=dev).float()[None]
    d_betas = torch.zeros_like(betas0, requires_grad=True)
    raw = torch.zeros(nv, 1, device=dev, requires_grad=True)
    sopt = torch.optim.Adam([{"params": [d_betas], "lr": LR_SHAPE}, {"params": [raw], "lr": LR_DISP}])
    steps = epochs * len(batches)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(sopt, steps, eta_min=LR_DISP * 0.1)

    def offsets():
        b = betas0 + d_betas
        n = vertex_normals(model.shaped(b)[0][0].detach(), faces_t)
        s = cap * torch.tanh(smooth(A, raw, SMOOTH_K)[:, None] / cap) * keep   # (V,1) m along the normal
        return b, s * n, s

    vis = [None] * len(batches)
    hist = []
    for ep in range(epochs):
        acc = {}
        for bi in rng.permutation(len(batches)):
            b, off, s = offsets()
            L, vis[bi] = batch_losses(ctx, batches[bi], prms[bi], b, off, None if ep % 5 == 0 else vis[bi])
            o_mir = off[mir] * torch.tensor([-1.0, 1.0, 1.0], device=dev)
            R = dict(beta=(d_betas ** 2).sum(),
                     disp=(s ** 2).mean() / DISP_SIGMA ** 2,
                     lap=((s[:, 0] - smooth(A, s[:, 0], 1)) ** 2).mean() / LAP_SIGMA ** 2,
                     sym=((off - o_mir) ** 2).sum(-1).mean() / SYM_SIGMA ** 2)
            loss = total_loss(L, SHAPE_INSIDE_W) + BETA_W * R["beta"] + DISP_W * R["disp"] + LAP_W * R["lap"] + SYM_W * R["sym"]
            sopt.zero_grad(); fopts[bi].zero_grad()
            loss.backward()
            sopt.step(); fopts[bi].step(); sched.step()
            for k, v in list(L.items()) + list(R.items()):
                acc[k] = acc.get(k, 0.0) + float(v.detach()) / len(batches)
        hist.append(acc)
        if ep % 10 == 0 or ep == epochs - 1:
            with torch.no_grad():
                _, _, s = offsets()
            log(f"shape epoch {ep}: " + "  ".join(f"{k} {acc[k]:.3f}" for k in ("kp", "face", "part", "normal", "cover", "inside"))
                + f"  |d_betas| {float(d_betas.norm()):.2f}  disp mean {float(s.abs().mean()) * 1000:.1f} mm"
                  f" max {float(s.abs().max()) * 1000:.1f} mm")
    with torch.no_grad():
        b, off, s = offsets()
    frames, extra, expr = dict(fit["frames"]), dict(fit.get("extra", {})), dict(fit.get("expr", {}))
    for q, p in zip(batches, prms):
        store(q, p, frames, extra, expr)
    return b[0].cpu().numpy(), off.cpu().numpy().astype(np.float32), frames, extra, expr, train, test


def run_shape(subject: Path, epochs=EPOCHS, reg_iters=150, log=print):
    from .outline import evaluate, summary
    from .register import mark_unused
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fit = torch.load(subject / "fit.pt", weights_only=False)
    if not fit.get("registered"):
        raise SystemExit("shape: run `register` first")
    if fit.get("offsets") is not None:
        log("shape: fit.pt already has a fitted shape; refitting from it")
    model = SMPLXLite(smplx_path(fit["gender"]), num_betas=len(fit["betas"]), device=dev)
    before = evaluate(subject, "fit.pt")
    betas, offs, frames, extra, expr, train, test = fit_shape(subject, fit, model, epochs, log)
    out = dict(fit)
    out.update(betas=betas, offsets=offs, frames=frames, extra=extra, expr=expr)
    # every frame (held-out ones included) gets its pose registered again on the new body
    fr, ex, er, _ = register(subject, out, model, reg_iters, log=lambda *_: None, keys=Context(subject, out, model).keys())
    out.update(frames=fr, extra=ex, expr=er, shape=True)
    shutil.copyfile(subject / "fit.pt", subject / "fit_before_shape.pt")
    torch.save(out, subject / "fit.pt")
    after = evaluate(subject, "fit.pt")
    for name, ks in (("fitted frames", train), ("held-out frames", test)):
        b = {k: before[k] for k in ks if k in before}; a = {k: after[k] for k in ks if k in after}
        log(f"shape: {name}\n  before {summary(b)}\n  after  {summary(a)}")
    mark_unused(subject, out, after, log)
    log(f"shape: saved to {subject / 'fit.pt'} (previous: fit_before_shape.pt)")
    return out
