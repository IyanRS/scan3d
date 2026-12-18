"""What else is in each frame besides the person.

* held objects: things in front of or attached to the person (guitar, microphone,
  mic stand) that hide the body. Sapiens labels them background, so without this
  the fit would push the body away from them. They are marked "unknown": the body
  may be behind them or not.
  Found with YOLO-seg: its person mask includes what the person holds, and its
  other instance masks catch the rest; whatever touches the target and is not
  Sapiens' person is held.
* cross-fades: frames that are a blend of two shots. Such a frame is explained
  better by mixing a frame before and a frame after it than by either one; in
  normal motion the mix shows double edges and explains it worse.

Saved to subjects/<name>/scene/<video>.npz (held packed per frame, blend score).
"""
import json
from pathlib import Path

import cv2
import numpy as np

from .sapiens import H, W, STORE, crop_affine, load_sapiens

BLEND_OFFS_S = (0.17, 0.33, 0.58, 0.83)   # seconds before/after (cross-fades last ~0.5-2 s)
BLEND_MAX = 1.25                   # scores above this are cross-fades


def limit_held(held, P, kp=None):
    """Only what lies within the person's own extent can hide the body: floor,
    furniture or people beside or behind them can't. The extent is the convex
    hull of the visible person plus all body keypoints, hidden ones included
    (Sapiens still places knees and ankles behind a guitar or a table)."""
    if held is None or not P.any():
        return held
    pts = cv2.findNonZero(P.astype(np.uint8)).reshape(-1, 2)
    if kp is not None:
        k = kp[(kp[:, 2] > 0.3)][:, :2]
        k = k[(k[:, 0] >= 0) & (k[:, 1] >= 0) & (k[:, 0] < P.shape[1]) & (k[:, 1] < P.shape[0])]
        pts = np.concatenate([pts, np.round(k).astype(pts.dtype)])
    hull = np.zeros(P.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts.reshape(-1, 1, 2).astype(np.int32)), 1)
    hull = cv2.dilate(hull, np.ones((5, 5), np.uint8)).astype(bool)
    return held & hull


def _held_mask(yres, P):
    """Map-resolution mask of things touching the target person that Sapiens calls background."""
    h, w = P.shape
    held = np.zeros_like(P)
    if yres.masks is None or not P.any():
        return held
    near = cv2.dilate(P.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    ms = yres.masks.data.cpu().numpy() > 0.5
    cls = yres.boxes.cls.cpu().numpy().astype(int)
    best, best_ov = None, 0.3 * P.sum()
    for m, c in zip(ms, cls):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        if c == 0:
            ov = (m & P).sum()
            if ov > best_ov:
                best, best_ov = m, ov
        elif (m & near).any():
            held |= m
    if best is not None:
        held |= best
    return held & ~P


def blend_scores(video, frames, read_frames):
    fps = cv2.VideoCapture(video).get(cv2.CAP_PROP_FPS) or 30.0
    BLEND_OFFS = sorted({max(1, round(t * fps)) for t in BLEND_OFFS_S})
    want = sorted({f + s * o for f in frames for o in (0, *BLEND_OFFS) for s in (-1, 1)})
    small = {}
    for i, bgr in read_frames(video, [x for x in want if x >= 0]):
        small[i] = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB), (128, 96),
                              interpolation=cv2.INTER_AREA).astype(np.float32)
    out = np.zeros(len(frames), np.float32)
    for j, f in enumerate(frames):
        if f not in small:
            continue
        t = small[f]
        for o in BLEND_OFFS:
            if f - o not in small or f + o not in small:
                continue
            a, b = small[f - o], small[f + o]
            dd = (a - b).reshape(-1)
            al = float(np.clip(dd @ (t - b).reshape(-1) / (dd @ dd + 1e-6), 0, 1))
            if not 0.2 < al < 0.8:
                continue
            dmix = np.abs(t - (al * a + (1 - al) * b)).mean()
            out[j] = max(out[j], min(np.abs(t - a).mean(), np.abs(t - b).mean()) / (dmix + 0.5))
    return out


def run_scene(subject: Path, log=print):
    from ultralytics import YOLO
    from .paths import MODELS, YOLO_WEIGHTS
    from .outline import target_person
    from .texture import read_frames
    sap = load_sapiens(subject)
    out_dir = subject / "scene"
    out_dir.mkdir(exist_ok=True)
    yolo = YOLO(str(MODELS / YOLO_WEIGHTS))
    for f in sorted((subject / "obs").glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        video = json.loads(f.with_suffix(".json").read_text())["video"]
        frames = [int(x) for x in d["frame"] if f"{f.stem}:{int(x)}" in sap]
        sq_of = {int(fr): s for fr, s in zip(d["frame"], d["sq"])}
        dst = out_dir / f"{f.stem}.npz"
        if dst.exists() and list(np.load(dst)["frame"]) == frames:
            continue
        held = []
        for fr, bgr in read_frames(video, frames):
            M = crop_affine(sq_of[fr])
            crop = cv2.warpAffine(bgr, M, (W, H), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_CUBIC)
            _, _, seg, kp = sap[f"{f.stem}:{fr}"]
            r = yolo(crop, verbose=False, retina_masks=False)[0]
            held.append(np.packbits(_held_mask(r, target_person(seg, kp))))
        blend = blend_scores(video, frames, read_frames)
        np.savez(dst, frame=np.array(frames), held=np.stack(held), blend=blend)
        n_b = int((blend > BLEND_MAX).sum())
        log(f"scene: {f.stem}: held objects in {sum(int(h.any()) for h in held)} of {len(frames)} frames, "
            f"{n_b} cross-fade frames -> {dst}")


def load_scene(subject: Path):
    """{key: (held (h,w) bool at Sapiens map resolution, blend score)}; empty if not computed."""
    res = {}
    shape = (H // STORE, W // STORE)
    for f in sorted((subject / "scene").glob("*.npz")) if (subject / "scene").exists() else []:
        d = np.load(f)
        held_all, blend = d["held"], d["blend"]          # read once, not once per frame
        for j, fr in enumerate(d["frame"]):
            held = np.unpackbits(held_all[j])[:shape[0] * shape[1]].reshape(shape).astype(bool)
            res[f"{f.stem}:{int(fr)}"] = (held, float(blend[j]))
    return res
