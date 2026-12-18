"""Turn a video into observations of the target person.

Pass 1: track every person (YOLO-seg + ByteTrack), embed faces on sampled
        frames, decide which tracks are the target (identity.decide_tracks).
Pass 2: for sampled frames of the target tracks, run MediaPipe pose (33 2D +
        3D landmarks) and multi-class segmentation (hair / skin / clothes) on
        a square crop, and store everything in subjects/<name>/obs/<video>.npz.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .identity import GROW_COS, OTHER_MARGIN, SAME_PERSON_COS, FaceEmbedder, Gallery, Others, decide_tracks, margin
from .paths import YOLO_WEIGHTS, MODELS, model_path

CROP = 384        # square crop resolution stored for fitting
HEAD_CROP = 512   # head-and-shoulders crop for hair analysis
SEG_BG, SEG_HAIR, SEG_BODY_SKIN, SEG_FACE_SKIN, SEG_CLOTHES, SEG_OTHER = range(6)
# MediaPipe pose landmark indices used below
NOSE, L_EAR, R_EAR, L_SH, R_SH, L_HIP, R_HIP = 0, 7, 8, 11, 12, 23, 24


def video_id(path: Path) -> str:
    st = path.stat()
    h = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
    return f"{path.stem[:40]}-{h[:8]}"


def square_box(x0, y0, x1, y1, pad=0.12):
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    return np.array([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2], np.float32)


def crop_square(img, box, size):
    """Crop a (possibly out-of-frame) square box and resize; borders are black."""
    x0, y0, x1, y1 = box
    s = size / (x1 - x0)
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    interp = cv2.INTER_NEAREST if img.dtype != np.uint8 or img.ndim == 2 else cv2.INTER_AREA
    return cv2.warpAffine(img, M, (size, size), flags=interp, borderValue=0)


class Detectors:
    """Lazily-created models, shared across videos."""

    def __init__(self):
        from ultralytics import YOLO
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        self.mp = mp
        MODELS.mkdir(exist_ok=True)
        self.yolo_path = str(MODELS / YOLO_WEIGHTS)
        self.YOLO = YOLO
        self.faces = FaceEmbedder()
        base = lambda n: mpt.BaseOptions(model_asset_path=str(model_path(n)))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base("pose_landmarker_heavy.task"),
            running_mode=vision.RunningMode.IMAGE, num_poses=1,
            min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.4))
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=base("selfie_multiclass_256x256.tflite"),
            running_mode=vision.RunningMode.IMAGE, output_category_mask=True,
            output_confidence_masks=False))

    def new_tracker(self):
        # a fresh YOLO instance per video resets the tracker state.
        # Ultralytics downloads the official weights to this path if missing.
        return self.YOLO(self.yolo_path)

    def _img(self, bgr):
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)

    def pose_on(self, bgr):
        r = self.pose.detect(self._img(bgr))
        if not r.pose_landmarks:
            return None
        h, w = bgr.shape[:2]
        kp = np.array([[p.x * w, p.y * h, min(p.visibility or 0, p.presence or 0)]
                       for p in r.pose_landmarks[0]], np.float32)
        world = np.array([[p.x, p.y, p.z] for p in r.pose_world_landmarks[0]], np.float32)
        return kp, world

    def segment(self, bgr):
        return self.seg.segment(self._img(bgr)).category_mask.numpy_view().squeeze().copy()


# ---------------------------------------------------------------- pass 1
def track_video(det: Detectors, path: Path, sample_fps: float, track_fps: float = 10.0,
                keep_masks: bool = True, progress=print):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    t_stride = max(1, round(fps / track_fps))
    s_stride = max(t_stride, round(fps / sample_fps) // t_stride * t_stride)
    yolo = det.new_tracker()
    samples = defaultdict(list)   # track id -> list of sample dicts
    faces = defaultdict(list)     # track id -> face embeddings
    thumbs = {}                   # track id -> (face width, best face image)
    W = H = None
    shot, prev_hist = 0, None
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % t_stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            H, W = frame.shape[:2]
            # A camera cut must end every track: otherwise the tracker can hand a
            # track id to whoever stands where the target stood in the last shot.
            hist = _frame_hist(frame)
            if prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < CUT_CORREL:
                shot += 1
                yolo = det.new_tracker()
            prev_hist = hist
            r = yolo.track(frame, persist=True, classes=[0], verbose=False,
                           retina_masks=True, tracker="bytetrack.yaml")[0]
            if i % s_stride == 0 and r.boxes is not None and r.boxes.id is not None:
                ids = r.boxes.id.int().cpu().numpy()
                boxes = r.boxes.xyxy.cpu().numpy()
                masks = r.masks.data.cpu().numpy() if r.masks is not None else None
                for k, (tid, b) in enumerate(zip(ids, boxes)):
                    if b[3] - b[1] < 0.2 * H:  # too small to be useful
                        continue
                    tid = shot * 10000 + int(tid)  # ids restart with every new tracker
                    sq = square_box(*b)
                    m = None
                    if keep_masks and masks is not None:  # bit-packed: 18 KB instead of 147 KB
                        m = np.packbits(crop_square((masks[k] > 0.5).astype(np.uint8), sq, CROP))
                    f = det.faces.best_face_in_box(frame, b, None if masks is None else masks[k])
                    samples[tid].append({"frame": i, "box": b.astype(np.float32),
                                         "sq": sq, "mask": m,
                                         "face": None if f is None else f[1]})
                    if f is not None:
                        faces[tid].append(f[1])
                        if f[0] > thumbs.get(tid, (0, None))[0]:
                            thumbs[tid] = (f[0], f[2].copy())
            if n and i % (t_stride * 50) == 0:
                progress(f"  tracking {path.name}: {100 * i / n:4.0f}%")
        i += 1
    cap.release()
    progress(f"  {path.name}: {shot + 1} camera shots")
    return {"fps": fps, "size": (W, H), "samples": samples, "faces": faces,
            "thumbs": {t: v[1] for t, v in thumbs.items()}}


CUT_CORREL = 0.6  # HSV histogram correlation between tracked frames below this = cut


def _frame_hist(frame):
    hsv = cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h).flatten()


# ---------------------------------------------------------------- pass 2
VETO_COS = 0.30   # a frame's own face below this vs the gallery: not the target
def _upright(kp):
    sh = (kp[L_SH, :2] + kp[R_SH, :2]) / 2
    hp = (kp[L_HIP, :2] + kp[R_HIP, :2]) / 2
    v = sh - hp
    return np.degrees(np.arctan2(abs(v[0]), -v[1])) < 25 if np.linalg.norm(v) > 1 else False


def pick_frames(sizes, n):
    """Indices of n frames out of len(sizes) (in time order): half spread evenly over
    time, so every shot and angle is represented, half the frames where the person
    is largest, since close-ups carry the most detail."""
    sizes = np.asarray(sizes, float)
    if len(sizes) <= n:
        return np.arange(len(sizes))
    keep = set(np.linspace(0, len(sizes) - 1, n // 2).astype(int).tolist())
    for k in np.argsort(-sizes, kind="stable"):
        if len(keep) >= n:
            break
        keep.add(int(k))
    return np.array(sorted(keep))


def observe_video(det: Detectors, path: Path, subject: Path, sample_fps=3.0,
                  max_frames=150, max_head_crops=20, force=False, progress=print):
    vid = video_id(path)
    obs_dir = subject / "obs"
    obs_dir.mkdir(exist_ok=True)
    out = obs_dir / f"{vid}.npz"
    if out.exists() and not force:
        progress(f"{path.name}: already processed ({out.name}); use --force to redo")
        return out
    gallery = Gallery(subject / "gallery.npy")
    if not len(gallery):
        raise RuntimeError("Subject has no face gallery yet. Run `enroll` first.")

    progress(f"{path.name}: pass 1 (tracking + identity)")
    others = Others(subject / "others.npz")
    tr = track_video(det, path, sample_fps, progress=progress)
    decision = decide_tracks(tr["faces"], gallery, others)
    targets = [t for t, (ok, _, _) in decision.items() if ok]
    for t, (ok, med, nf) in sorted(decision.items()):
        progress(f"  track {t}: faces={nf} score={med:.2f} -> {'TARGET' if ok else 'other'}")
    if not targets:
        progress(f"{path.name}: target person not found, skipping")
        return None
    todo = sorted((s for t in targets for s in tr["samples"][t]), key=lambda s: s["frame"])
    # per-frame veto: a visible face that clearly is someone else overrides the track
    def foreign(s):
        if s["face"] is None:
            return False
        return gallery.score(s["face"]) < VETO_COS or margin(s["face"], gallery, others) < OTHER_MARGIN
    vetoed = [s for s in todo if foreign(s)]
    todo = [s for s in todo if not foreign(s)]
    if vetoed:
        progress(f"  dropped {len(vetoed)} frames whose face did not match")
    if len(todo) > max_frames * 2:  # thin out before the expensive pass
        todo = [todo[k] for k in pick_frames([s["sq"][2] - s["sq"][0] for s in todo], max_frames * 2)]
    want = {s["frame"]: s for s in todo}

    progress(f"{path.name}: pass 2 (pose + segmentation on {len(want)} frames)")
    W, H = tr["size"]
    rec = defaultdict(list)
    heads = []
    cap = cv2.VideoCapture(str(path))
    i = 0
    last = max(want) if want else -1
    while i <= last:
        if not cap.grab():
            break
        if i in want:
            ok, frame = cap.retrieve()
            s = want[i]
            crop = crop_square(frame, s["sq"], CROP)
            pose = det.pose_on(crop)
            if pose is not None:
                kp_c, world = pose
                scale = (s["sq"][2] - s["sq"][0]) / CROP
                kp = kp_c.copy()
                kp[:, :2] = kp_c[:, :2] * scale + s["sq"][:2]
                inst = None if s["mask"] is None else \
                    np.unpackbits(s["mask"])[:CROP * CROP].reshape(CROP, CROP)
                # landmarks must sit on the tracked instance (not a neighbour)
                core = [L_SH, R_SH, L_HIP, R_HIP]
                pts = kp_c[core, :2].astype(int).clip(0, CROP - 1)
                on_inst = inst[pts[:, 1], pts[:, 0]].mean() if inst is not None else 1
                vis_ok = (kp[core, 2] > 0.5).sum() >= 3
                if on_inst >= 0.5 and vis_ok:
                    seg = det.segment(crop)
                    if inst is not None:
                        seg[cv2.dilate(inst, np.ones((5, 5), np.uint8)) == 0] = SEG_BG
                    rec["frame"].append(i)
                    rec["sq"].append(s["sq"])
                    rec["kp"].append(kp)
                    rec["world"].append(world)
                    rec["seg"].append(seg)
                    rec["image"].append(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
                    # head crops for hair: any upright view (back views show length best)
                    if kp[[L_SH, R_SH], 2].min() > 0.5 and _upright(kp):
                        heads.append((i, frame, kp, s))
                        if len(heads) > 3 * max_head_crops:  # bound memory: keep the biggest heads
                            heads.sort(key=_head_size, reverse=True)
                            del heads[2 * max_head_crops:]
        i += 1
    cap.release()
    n = len(rec["frame"])
    if n == 0:
        progress(f"{path.name}: no usable frames")
        return None
    if n > max_frames:
        keep = pick_frames([q[2] - q[0] for q in rec["sq"]], max_frames)
        rec = {k: [v[j] for j in keep] for k, v in rec.items()}
    _save_head_crops(det, heads, subject / "hair_crops" / vid, max_head_crops)

    np.savez_compressed(
        out, frame=np.array(rec["frame"]), sq=np.stack(rec["sq"]),
        kp=np.stack(rec["kp"]), world=np.stack(rec["world"]), seg=np.stack(rec["seg"]),
        image=np.array(rec["image"], dtype=object), size=np.array([W, H]),
        fps=np.array(tr["fps"]))
    # grow the face gallery, but only with faces that match confidently on their own:
    # adding everything from accepted tracks lets a wrong track poison the gallery
    new = [e for t in targets for e in tr["faces"][t]
           if gallery.score(e) >= GROW_COS and margin(e, gallery, others) >= 0.05]
    if new:
        gallery.add(np.stack(new))
        gallery.save()
    # and learn the other people: rejected tracks whose faces clearly aren't the subject
    for t, (ok, med, nf) in decision.items():
        if not ok and nf >= 5 and med < SAME_PERSON_COS:
            others.add(tr["faces"][t], gallery=gallery)
    others.save()
    meta = {"video": str(path), "id": vid, "frames": len(rec["frame"]),
            "tracks": {str(t): decision[t][1] for t in targets}}
    (obs_dir / f"{vid}.json").write_text(json.dumps(meta, indent=2))
    progress(f"{path.name}: saved {len(rec['frame'])} observations")
    return out


def _head_size(h):
    kp = h[2]
    return np.linalg.norm(kp[L_SH, :2] - kp[R_SH, :2]) + np.linalg.norm(kp[L_EAR, :2] - kp[R_EAR, :2])


def _save_head_crops(det, heads, out_dir: Path, k: int):
    """Head-and-shoulders crops (largest heads first) plus their hair masks."""
    if not heads:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    heads = sorted(heads, key=_head_size, reverse=True)
    picked, used = [], []
    for h in heads:  # avoid near-duplicate consecutive frames
        if all(abs(h[0] - u) > 15 for u in used):
            picked.append(h)
            used.append(h[0])
        if len(picked) >= k:
            break
    for idx, (fi, frame, kp, s) in enumerate(picked):
        sh = (kp[L_SH, :2] + kp[R_SH, :2]) / 2
        hp = (kp[L_HIP, :2] + kp[R_HIP, :2]) / 2
        torso = np.linalg.norm(sh - hp)
        c = (kp[NOSE, :2] * 0.6 + sh * 0.4) + np.array([0, 0.25 * torso])
        size = 1.5 * torso
        box = np.array([c[0] - size / 2, c[1] - size / 2, c[0] + size / 2, c[1] + size / 2])
        crop = crop_square(frame, box, HEAD_CROP)
        seg = det.segment(crop)
        scale = size / HEAD_CROP
        kp_c = kp.copy()
        kp_c[:, :2] = (kp[:, :2] - box[:2]) / scale
        cv2.imwrite(str(out_dir / f"{fi:06d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out_dir / f"{fi:06d}_seg.png"), seg)
        np.save(out_dir / f"{fi:06d}_kp.npy", kp_c)
