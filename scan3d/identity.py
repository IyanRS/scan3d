"""Face-based identity: detect faces, embed them, match against a subject gallery.

Uses OpenCV's YuNet detector and SFace recogniser (small ONNX models, no
compiler needed on Windows). Clothing changes between videos, so identity is
decided from faces; a whole track inherits the decision, which lets frames
where the face is hidden (back views) still be used.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .paths import model_path

SAME_PERSON_COS = 0.363  # OpenCV's recommended SFace cosine threshold
MIN_FACE_PX = 36


class FaceEmbedder:
    def __init__(self):
        self.det = cv2.FaceDetectorYN.create(
            str(model_path("face_detection_yunet_2023mar.onnx")), "", (320, 320), 0.7, 0.3, 50)
        self.rec = cv2.FaceRecognizerSF.create(
            str(model_path("face_recognition_sface_2021dec.onnx")), "")

    def faces(self, bgr: np.ndarray):
        """Return list of (face_row, embedding) for faces in an image."""
        h, w = bgr.shape[:2]
        if min(h, w) < MIN_FACE_PX:
            return []
        self.det.setInputSize((w, h))
        _, rows = self.det.detect(bgr)
        out = []
        if rows is None:
            return out
        for r in rows:
            if min(r[2], r[3]) < MIN_FACE_PX:
                continue
            aligned = self.rec.alignCrop(bgr, r)
            emb = self.rec.feature(aligned).reshape(-1)
            out.append((r, emb / (np.linalg.norm(emb) + 1e-9)))
        return out

    def best_face_in_box(self, frame: np.ndarray, box, mask=None):
        """Largest face inside the upper half of a person box, or None.

        With the person's instance mask (frame-sized), faces whose centre is not on
        that person are ignored: with people side by side, the box of one often
        contains the other's face.
        """
        x0, y0, x1, y1 = [int(v) for v in box]
        H, W = frame.shape[:2]
        bh = y1 - y0
        x0, x1 = max(0, x0), min(W, x1)
        y0c, y1c = max(0, y0), min(H, y0 + int(bh * 0.55))
        if x1 - x0 < MIN_FACE_PX or y1c - y0c < MIN_FACE_PX:
            return None
        crop = frame[y0c:y1c, x0:x1]
        fs = self.faces(crop)
        if mask is not None:
            def on_person(r):
                cx = min(int(x0 + r[0] + r[2] / 2), W - 1)
                cy = min(int(y0c + r[1] + r[3] / 2), H - 1)
                return mask[cy, cx] > 0.5
            fs = [f for f in fs if on_person(f[0])]
        if not fs:
            return None
        r, emb = max(fs, key=lambda t: t[0][2] * t[0][3])
        x, y, w, h = [int(v) for v in r[:4]]
        thumb = crop[max(0, y - h // 4):y + h + h // 4, max(0, x - w // 4):x + w + w // 4]
        return float(r[2]), emb, thumb


class Gallery:
    """Face embeddings of one subject, stored in subjects/<name>/gallery.npy."""

    MAX = 300

    def __init__(self, path: Path):
        self.path = path
        self.embs = np.load(path) if path.exists() else np.zeros((0, 128), np.float32)

    def __len__(self):
        return len(self.embs)

    def score(self, emb: np.ndarray) -> float:
        """Mean of the top-5 cosine similarities to the gallery."""
        if not len(self.embs):
            return -1.0
        s = np.sort(self.embs @ emb)[::-1][:5]
        return float(s.mean())

    def add(self, embs: np.ndarray):
        allv = np.concatenate([self.embs, np.asarray(embs, np.float32)], 0)
        if len(allv) > self.MAX:  # keep a diverse subset (farthest-point sampling)
            keep = [0]
            d = 1 - allv @ allv[0]
            for _ in range(self.MAX - 1):
                i = int(np.argmax(d))
                keep.append(i)
                d = np.minimum(d, 1 - allv @ allv[i])
            allv = allv[keep]
        self.embs = allv.astype(np.float32)

    def save(self):
        np.save(self.path, self.embs)


class Others:
    """Faces of the other people seen with the subject (bandmates, crowd, crew).

    Stored in subjects/<name>/others.npz as embeddings with a person label. Small,
    low-resolution faces often look a little like anyone, so "is this the subject?"
    is decided relative to the others: a face is the subject only when it is not
    clearly closer to someone else.
    """

    MAX_PER = 200

    def __init__(self, path: Path):
        self.path = path
        if path.exists():
            d = np.load(path)
            self.embs, self.labels = d["embs"].astype(np.float32), d["labels"]
        else:
            self.embs, self.labels = np.zeros((0, 128), np.float32), np.zeros(0, np.int64)

    def __len__(self):
        return len(self.embs)

    def best(self, emb: np.ndarray) -> float:
        """Highest per-person score (mean of that person's top-5 cosines)."""
        if not len(self.embs):
            return -1.0
        s = self.embs @ emb
        best = -1.0
        for lab in np.unique(self.labels):
            v = np.sort(s[self.labels == lab])[::-1][:5]
            best = max(best, float(v.mean()))
        return best

    def add(self, embs, label=None, gallery: "Gallery | None" = None):
        """Add one person's faces; faces that look like the subject are left out."""
        embs = np.asarray(embs, np.float32)
        if gallery is not None and len(gallery):
            embs = embs[[gallery.score(e) < GROW_COS for e in embs]]
        if not len(embs):
            return
        if label is None:
            label = int(self.labels.max()) + 1 if len(self.labels) else 0
        if len(embs) > self.MAX_PER:
            embs = embs[np.linspace(0, len(embs) - 1, self.MAX_PER).astype(int)]
        self.embs = np.concatenate([self.embs, embs])
        self.labels = np.concatenate([self.labels, np.full(len(embs), label)])

    def save(self):
        np.savez(self.path, embs=self.embs, labels=self.labels)


def margin(emb: np.ndarray, gallery: Gallery, others: Others | None) -> float:
    """How much more the face looks like the subject than like anyone else."""
    g = gallery.score(emb)
    return g - max(others.best(emb), SAME_PERSON_COS - 0.05) if others is not None and len(others) \
        else g - SAME_PERSON_COS


GROW_COS = 0.45      # faces at least this similar to the subject never count as "others"
OTHER_MARGIN = -0.08  # a face this much closer to someone else is not the subject


def decide_tracks(track_faces: dict[int, list[np.ndarray]], gallery: Gallery,
                  others: Others | None = None, min_faces: int = 2,
                  threshold: float = SAME_PERSON_COS + 0.05):
    """Pick the track ids that belong to the gallery's person.

    A track is accepted when most of its face sightings match the gallery and
    few of them look more like one of the other known people.
    Returns {track_id: (accepted, median_score, n_faces)}.
    """
    out = {}
    for tid, embs in track_faces.items():
        if not embs:
            out[tid] = (False, -1.0, 0)
            continue
        scores = np.array([gallery.score(e) for e in embs])
        med = float(np.median(scores))
        ok = len(embs) >= min_faces and med >= threshold and (scores >= SAME_PERSON_COS).mean() > 0.6
        if ok and others is not None and len(others):
            m = np.array([margin(e, gallery, others) for e in embs])
            ok = float(np.median(m)) >= 0 and (m < OTHER_MARGIN).mean() <= 0.2
        out[tid] = (bool(ok), med, len(embs))
    return out
