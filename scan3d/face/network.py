"""Where the points of the head model land in every head crop, from RealDenseFace (MIT code; its weights and FLAME are the user's own
copies), and a first rough head for telling good shots from bad.

RealDenseFace's video mode starts each frame from the one before, which breaks on pictures from different shots. Here every picture
finds its own pose, the shape they share is fitted over a varied set that fits well, and each picture is then fitted again.

Run by inputs.py inside the RealDenseFace checkout, whose packages it imports:
    python network.py CROPS OUT WEIGHTS FLAME HOLD
HOLD: a text file with the names of the crops that must never shape the head.
"""
import glob
import os
import sys

import cv2
import numpy as np
import torch

import common.fix_chumpy  # noqa: F401
from tracker import (FLAMEConfig, FaceBoxConfig, GNFlameOptimizer, GNFlameOptimizerConfig,
                     RealDenseFaceInferenceConfig, RealDenseFaceInferencer, load_fitting_config)
from common.types import FittingOutput

KEEP = 0.8          # share of frames (best fitting) allowed to shape the head
KEYS = 48           # frames used per shape round


def infer(inferencer, paths):
    out, ok = [], []
    for p in paths:
        rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        box = inferencer._detect_face_bbox(rgb)
        h, w = rgb.shape[:2]
        # Crops are centred on the target person; the detector returns only its
        # most confident face, which can be someone else in the background.
        centred = np.array([0.22 * w, 0.18 * h, 0.78 * w, 0.82 * h], np.float32)
        seen = box is not None and np.hypot((box[0] + box[2]) / 2 - w / 2, (box[1] + box[3]) / 2 - h / 2) <= 0.2 * w
        if not seen:
            box = centred
        o = inferencer.run(rgb, box)
        o = inferencer.run(rgb, o.face_bbox)
        ok.append(seen); out.append(o)   # ok: the face detector itself found the target's face
    return out, np.array(ok), rgb.shape[1], rgb.shape[0]


def frame_energy(opt, cv, cp, identity, xs, vc, vd, clv, dlv):
    """Data misfit per frame (no regularisers), as the tracker measures it."""
    v_can, j_can = opt._calc_canonical_flame(identity)
    e = []
    for t in range(xs.shape[0]):
        fv, fj, fvj, fjj = opt.solver_ops.expression_jacobian(
            xs[t], v_can, j_can, opt.expr_dirs, opt.pose_dirs, opt.lbs_weights)
        r, _ = opt.solver_ops.assemble_x_system(
            cv, cp, fv, fj, vc[t], vd[t], clv[t], dlv[t], xs[t], fvj, fjj,
            opt.config.correspondence_weight, opt.config.relative_depth_weight, 0.0, 0.0,
            opt.key_vertex_ids)
        e.append(float((r ** 2).sum()))
    return np.array(e)


@torch.no_grad()
def main():
    src, dst, W, FLAME, held = sys.argv[1:6]
    rounds = 3
    os.makedirs(dst, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(src, "*.png")) + glob.glob(os.path.join(src, "*.jpg")))
    flame = FLAMEConfig(flame_model_path=FLAME, flame_assets_path=os.path.join(W, "flame", "flame_assets.npz"),
                        num_expressions=100)
    inferencer = RealDenseFaceInferencer(
        RealDenseFaceInferenceConfig(model_config_path="configs/model/vitb.yaml",
                                     model_weights_path=os.path.join(W, "realdenseface", "vitb.pth"),
                                     flame=flame, device="cuda", compile_model=False),
        FaceBoxConfig(model_weights_path=os.path.join(W, "facebox", "face_box.pth"), device="cuda"))
    opt = GNFlameOptimizer(load_fitting_config("configs/fitting/video_offline.yaml",
                                               GNFlameOptimizerConfig, flame=flame, device="cuda"))

    outs, found, iw, ih = infer(inferencer, paths)
    idx = np.arange(len(paths))
    print(f"face detector found the target's face in {found.sum()}/{len(paths)} frames; "
          f"the rest are posed but never shape the head")
    dev = "cuda"
    vc = torch.tensor(np.stack([outs[i].vertex_coord for i in idx]), device=dev)
    vc[..., 0] /= iw; vc[..., 1] /= ih
    vd = torch.tensor(np.stack([outs[i].vertex_depth for i in idx]), device=dev)
    clv = opt._apply_eye_region_boost(torch.tensor(np.stack([outs[i].vertex_coord_log_var for i in idx]), device=dev))
    dlv = torch.tensor(np.stack([outs[i].vertex_depth_log_var for i in idx]), device=dev)
    n = len(idx)

    # Camera: the crops are face-centred, so one field of view serves all;
    # take the median of per-frame searches over a spread of frames.
    fovs = []
    for t in np.linspace(0, n - 1, 12).astype(int):
        f, *_ = opt._register_wi_fov_search(iw, ih, vc[t], vd[t], clv[t], dlv[t],
                                            init_identity=torch.zeros(300, device=dev))
        fovs.append(f)
    fov = float(np.median(fovs))
    print("field of view per frame:", np.round(fovs, 1), "-> using", round(fov, 2))
    cam = opt._build_config_camera(iw, ih, fov)
    cv, cp = opt._single_camera_matrices(cam)

    identity = torch.zeros(300, device=dev)
    v0, j0 = opt._calc_canonical_flame(identity)
    xs = torch.stack([opt._register_pose(cv, cp, vc[t], vd[t], clv[t], dlv[t], v0, j0) for t in range(n)])
    xs = opt._track_pass(cv, cp, identity, xs, vc, vd, clv, dlv, desc="pose")

    hold = set(open(held, encoding="utf8").read().splitlines())
    usable = np.array([os.path.basename(paths[i]) not in hold for i in idx]) & found[idx]
    print(f"{len(hold & set(os.path.basename(p) for p in paths))} frames held out for scoring; "
          f"{usable.sum()} may shape the head")
    for r in range(rounds):
        e = frame_energy(opt, cv, cp, identity, xs, vc, vd, clv, dlv)
        good = np.flatnonzero((e <= np.quantile(e[usable], KEEP)) & usable)
        k = min(KEYS, len(good))
        kf = good[opt._select_keyframes(identity, xs[good], k).cpu().numpy()]
        kf_t = torch.as_tensor(kf, device=dev)
        identity, _ = opt._register(cv, cp, vc[kf_t], vd[kf_t], clv[kf_t], dlv[kf_t],
                                    init_identity=identity, init_x=xs[kf_t])
        xs = opt._track_pass(cv, cp, identity, xs, vc, vd, clv, dlv, desc=f"round {r + 1}")
        print(f"round {r + 1}: shape-code size {identity.norm():.2f}, median misfit {np.median(e):.4f}, "
              f"worst-kept {e[good].max():.4f}")

    e = frame_energy(opt, cv, cp, identity, xs, vc, vd, clv, dlv)
    fit = FittingOutput(identity=identity, x=xs, camera_fov_y=fov)
    verts, _ = opt.decode(fit)
    v_can, _ = opt._calc_canonical_flame(identity)
    np.savez(os.path.join(dst, "stills.npz"), identity=identity.cpu().numpy(), x=xs.cpu().numpy(),
             fov=fov, energy=e, frames=np.array([os.path.basename(paths[i]) for i in idx]),
             verts=verts.cpu().numpy().astype(np.float32), neutral=v_can.cpu().numpy(),
             faces=opt.faces.cpu().numpy() if hasattr(opt, "faces") else np.zeros(0),
             cam_view=cv.cpu().numpy(), cam_proj=cp.cpu().numpy(), width=iw, height=ih,
             seen=found[idx], usable=usable)
    np.savez(os.path.join(dst, "preds.npz"), vc=vc.cpu().numpy(), vd=vd.cpu().numpy(),
             clv=clv.cpu().numpy(), dlv=dlv.cpu().numpy())
    print("saved", os.path.join(dst, "stills.npz"))


if __name__ == "__main__":
    main()
