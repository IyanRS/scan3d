"""Hands: precise finger keypoints from close-up crops, and how well a fit matches them.

In a whole-person crop a hand covers a few dozen pixels and Sapiens' heatmaps
are a quarter of the input resolution, so finger keypoints are only rough.
`run_hand_crops` takes each visible hand's rough keypoints, cuts a close-up of
the hand (with some forearm for context) from the original video frame, and runs
Sapiens pose on it again: several times more pixels per finger. The 21 keypoints
of each hand are saved in frame pixels in subjects/<name>/sapiens_hands/<video>.npz:

  frame (N,)        video frame index
  kp    (N,2,21,3)  [left, right] hand, HAND_NAMES order, frame px + confidence
  box   (N,2,4)     the close-up's square in frame px (zero if the hand wasn't cut out)

`hand_report` measures how far a fit's hand joints land from those keypoints.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .body_model import J
from .sapiens import H, KP, W, crop_affine, load_sapiens
from .texture import read_frames

# Sapiens 2 keypoints308: per hand, thumb4 (tip) .. pinky_finger_third_joint (knuckle), then the wrist
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
SAP_FINGER = {"thumb": "thumb", "index": "forefinger", "middle": "middle_finger",
              "ring": "ring_finger", "pinky": "pinky_finger"}
HAND_NAMES = ["wrist"] + [f"{f}_{p}" for f in FINGERS for p in ("base", "mid", "end", "tip")]


def sapiens_hand_ids(side: str) -> list[int]:
    """Indices in keypoints308 of one hand's 21 keypoints, HAND_NAMES order."""
    first = 21 if side == "right" else 42             # right hand 21..41, left hand 42..62
    ids = [KP[f"{side}_wrist"]]
    for k in range(5):                                # each finger: 4 (tip), 3, 2, third_joint (base)
        tip, end, mid, base = first + 4 * k, first + 4 * k + 1, first + 4 * k + 2, first + 4 * k + 3
        ids += [base, mid, end, tip]
    return ids


SIDES = ("left", "right")
SAP_IDS = {s: sapiens_hand_ids(s) for s in SIDES}
MIN_CONF = 0.3          # a keypoint counts as seen above this
MIN_SEEN = 8            # hand keypoints that must be seen to cut out a close-up
CROP_SCALE = 2.4        # close-up side / hand extent (keeps the wrist and some forearm)
MIN_SIDE = 40           # px: smallest close-up side in the frame
EDGE = 0.01             # keypoints this close to the frame edge (fraction of its longer side) are
                        # dropped: a wrist out of view gets placed on the edge


def smplx_hand_points(model) -> dict[str, list[tuple[str, int]]]:
    """Per side, 21 ('joint'|'vertex', id) in HAND_NAMES order. SMPL-X has three joints per
    finger (base, mid, end knuckles); the tip is the vertex of the last segment that lies
    furthest along it."""
    v = model.v_template.detach().cpu().numpy()
    Wt = model.weights.detach().cpu().numpy()
    jr = model.J_regressor.detach().cpu().numpy() if hasattr(model, "J_regressor") else None
    jt = jr @ v if jr is not None else model.joints_template().detach().cpu().numpy()
    out = {}
    for side in SIDES:
        pts = [("joint", J[f"{side}_wrist"])]
        for f in FINGERS:
            j1, j2, j3 = (J[f"{side}_{f}{i}"] for i in (1, 2, 3))
            seg = np.nonzero(Wt.argmax(1) == j3)[0]
            d = jt[j3] - jt[j2]
            tip = int(seg[np.argmax((v[seg] - jt[j3]) @ d)])
            pts += [("joint", j1), ("joint", j2), ("joint", j3), ("vertex", tip)]
        out[side] = pts
    return out


def _hand_box(kp_frame):
    """Square close-up around one hand's keypoints (frame px), or None if too little is seen."""
    seen = kp_frame[:, 2] > MIN_CONF
    if seen.sum() < MIN_SEEN:
        return None
    p = kp_frame[seen, :2]
    c = (p.min(0) + p.max(0)) / 2
    ext = max((p.max(0) - p.min(0)).max(), 1.0)
    side = max(ext * CROP_SCALE, MIN_SIDE)
    return np.float32([c[0] - side / 2, c[1] - side / 2, c[0] + side / 2, c[1] + side / 2])


def _decode(hm, out_hw):
    """Heatmaps (K,h,w) -> (K,3) keypoints in model-input px + confidence (quarter-step refinement)."""
    K_, hh, ww = hm.shape
    sc, idx = hm.view(K_, -1).max(1)
    ys, xs = (idx // ww).float(), (idx % ww).float()
    xi, yi, ar = xs.long(), ys.long(), torch.arange(K_)
    gx = hm[ar, yi, (xi + 1).clamp(max=ww - 1)] - hm[ar, yi, (xi - 1).clamp(min=0)]
    gy = hm[ar, (yi + 1).clamp(max=hh - 1), xi] - hm[ar, (yi - 1).clamp(min=0), xi]
    xs, ys = xs + 0.25 * gx.sign(), ys + 0.25 * gy.sign()
    sx, sy = out_hw[1] / ww, out_hw[0] / hh
    return torch.stack([(xs + 0.5) * sx - 0.5, (ys + 0.5) * sy - 0.5, sc], -1).cpu().numpy()


def _to_frame(kp, M):
    """Keypoints in crop px -> frame px through the inverse of the 2x3 crop affine."""
    Mi = cv2.invertAffineTransform(M)
    out = kp.copy()
    out[:, :2] = kp[:, :2] @ Mi[:, :2].T + Mi[:, 2]
    return out


@torch.no_grad()
def run_hand_crops(subject: Path, log=print):
    from .sapiens import _model
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sap = load_sapiens(subject)
    out_dir = subject / "sapiens_hands"
    out_dir.mkdir(exist_ok=True)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    m = None
    for f in sorted((subject / "obs").glob("*.npz")):
        out = out_dir / f"{f.stem}.npz"
        frames = sorted(int(k.rsplit(":", 1)[1]) for k in sap if k.rsplit(":", 1)[0] == f.stem)
        if out.exists() and list(np.load(out)["frame"]) == frames:
            log(f"hands: {f.stem} already done")
            continue
        video = json.loads(f.with_suffix(".json").read_text())["video"]
        n = len(frames)
        kp = np.zeros((n, 2, 21, 3), np.float32)
        box = np.zeros((n, 2, 4), np.float32)
        t0, n_cut = time.time(), 0
        for i, (fr, bgr) in enumerate(read_frames(video, frames)):
            A, _, _, kps = sap[f"{f.stem}:{fr}"]
            if kps is None:
                continue
            Af = np.float32(A)                                     # frame px -> stored-map px
            for si, side in enumerate(SIDES):
                rough = _to_frame(kps[SAP_IDS[side]], Af)
                kp[i, si] = rough
                bx = _hand_box(rough)
                if bx is None:
                    continue
                M = crop_affine(bx, margin=1.0)
                crop = cv2.warpAffine(bgr, M, (W, H), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_CUBIC,
                                      borderMode=cv2.BORDER_REPLICATE)
                if m is None:
                    m = _model("pose", dev)
                x = torch.as_tensor(crop[..., ::-1].copy(), device=dev).permute(2, 0, 1)[None].float() / 255
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                    hm = m(pixel_values=(x - mean) / std).heatmaps.float()[0]
                full = _decode(hm, (H, W))
                # in a close-up the model can mistake which hand it is: take whichever of its two
                # hands lies on the rough keypoints
                best, best_d = None, np.inf
                for other in SIDES:
                    cand = _to_frame(full[SAP_IDS[other]], M)
                    ok = (rough[:, 2] > MIN_CONF) & (cand[:, 2] > MIN_CONF)
                    if ok.sum() < MIN_SEEN // 2:
                        continue
                    d = np.median(np.linalg.norm(cand[ok, :2] - rough[ok, :2], axis=1))
                    if d < best_d:
                        best, best_d = cand, d
                ext = (bx[2] - bx[0]) / CROP_SCALE
                if best is not None and best_d < 0.5 * ext:        # else the close-up found another hand
                    kp[i, si] = best
                    box[i, si] = bx
                    n_cut += 1
        np.savez(out, frame=np.array(frames), kp=kp, box=box)
        log(f"hands: {n_cut} hand close-ups in {n} frames of {f.stem} in {time.time() - t0:.0f}s -> {out.name}")
    if m is not None:
        del m
        torch.cuda.empty_cache()


def load_hands(subject: Path):
    """{ 'video:frame': (kp (2,21,3) frame px, box (2,4)) } for the hands cut out as close-ups.
    Keypoints on or past the frame edge get confidence 0."""
    res = {}
    for f in sorted((subject / "sapiens_hands").glob("*.npz")) if (subject / "sapiens_hands").exists() else []:
        d = np.load(f)
        kp, box = d["kp"].copy(), d["box"]
        obs = subject / "obs" / f"{f.stem}.npz"
        if obs.exists():
            w, h = (float(x) for x in np.load(obs, allow_pickle=True)["size"])
            m = EDGE * max(w, h)
            off = (kp[..., 0] < m) | (kp[..., 0] > w - m) | (kp[..., 1] < m) | (kp[..., 1] > h - m)
            kp[..., 2][off] = 0
        for j, fr in enumerate(d["frame"]):
            res[f"{f.stem}:{int(fr)}"] = (kp[j], box[j])
    return res


def hand_length_px(joints, f, side_axis=-2):
    """Each hand's length (wrist to middle-finger knuckle) in frame px, from the body model:
    its 3D length over its distance from the camera. joints (...,55,3) in camera space -> (...,2)
    for (left, right). Keypoints can't give this reliably: the wrist is often out of view."""
    w = joints[..., [J["left_wrist"], J["right_wrist"]], :]
    m = joints[..., [J["left_middle1"], J["right_middle1"]], :]
    return f * (w - m).norm(dim=-1) / w[..., 2].clamp(min=0.05)


@torch.no_grad()
def hand_report(subject: Path, fit_name="fit.pt", keys=None, log=print):
    """How far the fit's hand joints land from the close-up keypoints, relative to hand size.

    Error per keypoint / hand length (wrist to middle-finger knuckle, from the fitted model). Reports the
    median and the share within 10% and 20% of the hand length, over all close-up hands."""
    from .body_model import SMPLXLite
    from .outline import frame_focal
    from .paths import smplx_path
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fit = torch.load(subject / fit_name, weights_only=False)
    hands = load_hands(subject)
    model = SMPLXLite(smplx_path(fit["gender"]), num_betas=len(fit["betas"]), device=dev)
    pts = smplx_hand_points(model)
    sizes = {f.stem: np.load(f, allow_pickle=True)["size"] for f in (subject / "obs").glob("*.npz")}
    betas = torch.as_tensor(fit["betas"], device=dev).float()[None]
    offs = fit.get("offsets")
    offs = None if offs is None else torch.as_tensor(offs, device=dev).float()
    used = fit.get("used")
    allk = [k for i, k in enumerate(fit["frames"]) if used is None or bool(used[i])]
    keys = [k for k in (keys or allk) if k in hands and k in fit["frames"]]
    rel, per = [], {"fingers": [], "tips": []}
    for k in keys:
        kp, box = hands[k]
        g, p, t = (torch.as_tensor(np.asarray(x, np.float32), device=dev) for x in fit["frames"][k][:3])
        ex = fit.get("extra", {}).get(k)
        ex = torch.zeros(33, 3, device=dev) if ex is None else torch.as_tensor(np.asarray(ex, np.float32), device=dev)
        e = fit.get("expr", {}).get(k)
        e = None if e is None else torch.as_tensor(np.asarray(e, np.float32), device=dev)[None]
        o = model(betas, g[None], p.view(1, 21, 3), t[None], ex[None], offs, expr=e)
        size = [float(x) for x in sizes[k.rsplit(":", 1)[0]]]
        f = frame_focal(fit, k, size)
        for si, side in enumerate(SIDES):
            if not box[si].any():
                continue
            X = torch.stack([o.joints[0, i] if kind == "joint" else o.vertices[0, i] for kind, i in pts[side]])
            uv = (X[:, :2] / X[:, 2:3] * f + torch.tensor(size, device=dev) / 2).cpu().numpy()
            meas = kp[si]
            L = float(hand_length_px(o.joints[0], f)[si])
            ok = meas[:, 2] > MIN_CONF
            if ok.sum() < MIN_SEEN:
                continue
            r = np.linalg.norm(uv - meas[:, :2], axis=1) / L
            rel.append(np.where(ok, r, np.nan))
    if not rel:
        log("hands: no close-up hands to measure")
        return None
    rel = np.array(rel)                                            # (hands, 21)
    fing = rel[:, 1:].ravel(); fing = fing[~np.isnan(fing)]
    tips = rel[:, 4::4].ravel(); tips = tips[~np.isnan(tips)]
    res = dict(hands=len(rel), median=float(np.median(fing)), within10=float((fing < 0.1).mean()),
               within20=float((fing < 0.2).mean()), tips_median=float(np.median(tips)))
    log(f"hands ({fit_name}, {res['hands']} hands): finger keypoint error median {100 * res['median']:.0f}% "
        f"of hand length, {100 * res['within10']:.0f}% within 10%, {100 * res['within20']:.0f}% within 20%; "
        f"fingertips {100 * res['tips_median']:.0f}%")
    return res
