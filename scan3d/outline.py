"""How well the fitted body's outline matches each frame (Sapiens 2 segmentation).

The body has no clothes or hair, so the two rules are:
  * where skin shows, the body must cover it            -> "missed skin"
  * the body must stay inside the person (clothes incl.) -> "spill"
Both are measured as distances in % of the person's crop height, along the
outlines, so a 1 means the edge is off by 1% of the person's size.
"""
from pathlib import Path

import cv2
import numpy as np
import torch

from .body_model import SMPLXLite
from .paths import smplx_path
from .sapiens import CLASSES, CLOTH_IDS, HAIR_IDS, load_sapiens

SKIN_IDS = [i for i in range(1, len(CLASSES)) if i not in CLOTH_IDS + HAIR_IDS]


def frame_focal(fit, key, size):
    """Focal length in frame pixels for one frame of a fit (per-frame if known)."""
    f = fit.get("focal", {}).get(key) if isinstance(fit.get("focal"), dict) else None
    return float(f) if f else fit.get("focal_mult", 0.9) * max(size)


def body_mask(V, faces, A, shape):
    """Silhouette of posed vertices V (frame camera, already projected to frame px as uv)."""
    uv = V @ A[:, :2].T + A[:, 2]
    m = np.zeros(shape, np.uint8)
    tri = np.round(uv[faces] * 4).astype(np.int32)
    for t in tri:
        cv2.fillConvexPoly(m, t, 1, shift=2)
    return m > 0


def target_person(seg, kp):
    """Sapiens person mask restricted to the components holding the target's keypoints."""
    person = (seg > 0).astype(np.uint8)
    n, lab = cv2.connectedComponents(person)
    keep = set()
    if kp is not None:
        for x, y, c in kp:
            if c > 0.3:
                xi, yi = int(round(x)), int(round(y))
                if 0 <= yi < seg.shape[0] and 0 <= xi < seg.shape[1] and lab[yi, xi] > 0:
                    keep.add(lab[yi, xi])
    if not keep:
        return person > 0
    return np.isin(lab, list(keep))


def edge(m):
    return m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def in_frame(A, shape, size):
    """Map pixels that show part of the video frame (crops can reach past its edges)."""
    h, w = shape
    Ai = cv2.invertAffineTransform(np.float32(A))
    ys, xs = np.mgrid[0:h, 0:w]
    u = Ai[0, 0] * xs + Ai[0, 1] * ys + Ai[0, 2]
    v = Ai[1, 0] * xs + Ai[1, 1] * ys + Ai[1, 2]
    return (u >= 0) & (u < size[0]) & (v >= 0) & (v < size[1])


def score_frame(M, seg, kp, valid=None, held=None):
    if valid is not None:
        M = M & valid                  # body parts outside the picture can't be checked
    P = target_person(seg, kp)
    S = P & np.isin(seg, SKIN_IDS)
    # behind a held object (guitar, mic) the body may or may not be: never "spill"
    from .scene import limit_held
    Pk = P if held is None else P | limit_held(held, P, kp)
    h = seg.shape[0]
    pct = 100.0 / h
    # missed skin: skin outline pixels that border the background, distance to the body
    skin_edge = edge(S) & cv2.dilate((~P).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    d_to_body = cv2.distanceTransform((~M).astype(np.uint8), cv2.DIST_L2, 5)
    missed = d_to_body[skin_edge] * pct if skin_edge.any() else np.zeros(0)
    # spill: body outline pixels, distance to the person
    d_to_person = cv2.distanceTransform((~Pk).astype(np.uint8), cv2.DIST_L2, 5)
    e = edge(M) if valid is None else edge(M) & cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    spill = d_to_person[e] * pct if M.any() else np.zeros(0)
    return {
        "missed": float(missed.mean()) if len(missed) else 0.0,
        "spill": float(spill.mean()) if len(spill) else 0.0,
        "skin_cov": float((M & S).sum() / max(S.sum(), 1)),
        "inside": float((M & Pk).sum() / max(M.sum(), 1)),
    }


@torch.no_grad()
def evaluate(subject: Path, fit_name="fit.pt", keys=None, return_masks=False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fit = torch.load(subject / fit_name, weights_only=False)
    m = SMPLXLite(smplx_path(fit["gender"]), num_betas=len(fit["betas"]), device=dev)
    faces = np.asarray(m.faces)
    from .scene import load_scene
    sap = load_sapiens(subject)
    scene = load_scene(subject)
    size = (1440, 1080)
    import glob
    for f in glob.glob(str(subject / "obs" / "*.npz")):
        size = tuple(int(v) for v in np.load(f)["size"])
        break
    betas = torch.as_tensor(fit["betas"], device=dev).float()[None]
    offs = None if fit.get("offsets") is None else torch.as_tensor(fit["offsets"], device=dev).float()
    out, masks = {}, {}
    used = dict(zip(fit["frames"], fit.get("used", [True] * len(fit["frames"]))))
    for key, (go, pose, tr) in fit["frames"].items():
        if keys is not None and key not in keys:
            continue
        if key not in sap or not used[key]:
            continue
        A, _, seg, kp = sap[key]
        ex = fit.get("extra", {}).get(key)
        ex = None if ex is None else torch.as_tensor(ex, device=dev)[None]
        t = lambda x: torch.as_tensor(x, device=dev)[None]
        e = fit.get("expr", {}).get(key)
        V = m(betas, t(go), t(pose).view(1, 21, 3), t(tr), ex, offs,
              expr=None if e is None else t(e).float()).vertices[0].cpu().numpy()
        f = frame_focal(fit, key, size)
        uv = V[:, :2] / V[:, 2:3] * f + np.array(size) / 2
        M = body_mask(uv, faces, A, seg.shape)
        out[key] = score_frame(M, seg, kp, in_frame(A, seg.shape, size), scene[key][0] if key in scene else None)
        if return_masks:
            masks[key] = M
    return (out, masks) if return_masks else out


def summary(res):
    a = {k: np.array([r[k] for r in res.values()]) for k in ("missed", "spill", "skin_cov", "inside")}
    return (f"{len(res)} frames | missed skin edge {np.median(a['missed']):.2f}% (p90 {np.percentile(a['missed'], 90):.2f}) | "
            f"spill {np.median(a['spill']):.2f}% (p90 {np.percentile(a['spill'], 90):.2f}) | "
            f"skin covered {np.median(a['skin_cov']) * 100:.0f}% | body inside person {np.median(a['inside']) * 100:.0f}%")
