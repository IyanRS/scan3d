"""Describe the subject's hair in a form a Blender script can rebuild.

Two sources, merged into subjects/<name>/hair.json:

1. Measurements from the hair segmentation masks of the head-and-shoulders
   crops: where the hair ends relative to the shoulders, width, bangs, crown
   coverage and colour. These are numbers in body units, so they transfer to
   the fitted body directly.
2. Optional: a description from Claude (vision) of things masks can't
   measure well - texture (straight/wavy/curly/coily), style (loose, ponytail,
   bun, braids...), parting and fringe type. Images are sent to the Anthropic
   API only when you pass --describe.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from .observe import (L_EAR, L_HIP, L_SH, NOSE, R_EAR, R_HIP, R_SH, SEG_FACE_SKIN,
                      SEG_HAIR)

L_EYE, R_EYE, MOUTH_L, MOUTH_R = 2, 5, 9, 10

LENGTHS = ["bald", "buzz", "short", "ear", "chin", "shoulder", "armpit", "mid_back",
           "waist", "longer"]
# where the longest hair ends, metres below the shoulder line (negative = above)
LENGTH_BOTTOM_M = {"ear": -0.12, "chin": -0.06, "shoulder": 0.02, "armpit": 0.12,
                   "mid_back": 0.25, "waist": 0.42, "longer": 0.6}
SHORT_TOP_CM = {"bald": 0.0, "buzz": 0.8, "short": 5.0}


# ------------------------------------------------------------ measurements
def _view(kp, seg=None, head=None, radius=None):
    eyes = min(kp[L_EYE, 2], kp[R_EYE, 2])
    if kp[NOSE, 2] < 0.3 and eyes < 0.3:
        return "back"
    if seg is not None:
        # The pose model often "sees" a face on the back of a head; the
        # segmenter doesn't: from behind, the head is hair with little face skin.
        ys, xs = np.ogrid[:seg.shape[0], :seg.shape[1]]
        disc = (xs - head[0]) ** 2 + (ys - head[1]) ** 2 < radius ** 2
        face = int(((seg == SEG_FACE_SKIN) & disc).sum())
        hair = int(((seg == SEG_HAIR) & disc).sum())
        if face < 0.12 * (face + hair + 1):
            return "back"
    if eyes > 0.6 and kp[L_EAR, 2] > 0.4 and kp[R_EAR, 2] > 0.4:
        return "front"
    return "side"


def measure_crop(img, seg, kp):
    sh = (kp[L_SH, :2] + kp[R_SH, :2]) / 2
    hp = (kp[L_HIP, :2] + kp[R_HIP, :2]) / 2
    T = float(np.linalg.norm(sh - hp))
    if T < 20:
        return None
    head = (kp[L_EAR, :2] + kp[R_EAR, :2] + kp[NOSE, :2]) / 3
    eye_y = (kp[L_EYE, 1] + kp[R_EYE, 1]) / 2
    view = _view(kp, seg, head, 0.35 * T)
    hair = (seg == SEG_HAIR).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hair)
    keep = np.zeros_like(hair)
    facial = 0
    ys, xs = np.mgrid[:hair.shape[0], :hair.shape[1]]
    for c in range(1, n):
        if stats[c, cv2.CC_STAT_AREA] < 30:
            continue
        m = lab == c
        d = np.hypot(xs[m] - head[0], ys[m] - head[1]).min()
        if d >= 0.6 * T:
            continue
        # Scalp hair reaches above the eye line. A blob that starts below it and
        # isn't seen from behind is a moustache/beard: it must not count as length.
        if view != "back" and stats[c, cv2.CC_STAT_TOP] > eye_y:
            facial += int(stats[c, cv2.CC_STAT_AREA])
            continue
        keep[m] = 1
    r = {"view": view, "torso_px": T, "facial_hair_px": facial}
    person = seg > 0
    col = person[:, int(np.clip(head[0], 0, seg.shape[1] - 1))]
    top = np.argmax(col) if col.any() else head[1]
    r["head_top_rel"] = float((top - sh[1]) / T)
    r["ear_rel"] = float(((kp[L_EAR, 1] + kp[R_EAR, 1]) / 2 - sh[1]) / T)
    mouth_y = (kp[MOUTH_L, 1] + kp[MOUTH_R, 1]) / 2
    r["mouth_rel"] = float((mouth_y - sh[1]) / T)
    if not keep.any():
        r["hair_px"] = 0
        return r
    hy, hx = np.nonzero(keep)
    r["hair_px"] = int(len(hy))
    r["bottom_rel"] = float((np.percentile(hy, 99) - sh[1]) / T)
    # crown coverage: share of the head above the eye line that is hair
    above = person[:int(max(eye_y, 1))]
    r["crown_hair_frac"] = float(keep[:int(max(eye_y, 1))].sum() / max(above.sum(), 1))
    if r["view"] == "front":
        fw = (seg == SEG_FACE_SKIN)
        row = int(np.clip(eye_y, 0, seg.shape[0] - 1))
        fx = np.nonzero(fw[row])[0]
        band = keep[int(max(eye_y - 0.3 * T, 0)):int(max(kp[L_EAR, 1], kp[R_EAR, 1]) + 1)]
        bx = np.nonzero(band.any(0))[0]
        if len(fx) > 5 and len(bx):
            r["width_ratio"] = float((bx.max() - bx.min()) / (fx.max() - fx.min()))
        dv = max(mouth_y - eye_y, 5)
        x0, x1 = sorted([int(kp[L_EYE, 0]), int(kp[R_EYE, 0])])
        y0, y1 = int(eye_y - 0.9 * dv), int(eye_y - 0.25 * dv)
        if x1 > x0 + 3 and y1 > y0 and y0 >= 0:
            r["bangs_frac"] = float(keep[y0:y1, x0:x1].mean())
            # how far down the fringe reaches (in eye-mouth units above the eyes)
            cols = keep[:int(eye_y), x0:x1]
            low = np.nonzero(cols.any(1))[0]
            r["fringe_low_rel"] = float((eye_y - low.max()) / dv) if len(low) else None
    # colour: interior hair pixels only
    inner = cv2.erode(keep, np.ones((5, 5), np.uint8)).astype(bool)
    if inner.sum() > 50:
        px = img[inner][:, ::-1].astype(np.float32) / 255  # BGR->RGB
        r["rgb_median"] = np.median(px, 0).tolist()
        lum = px @ np.array([0.2126, 0.7152, 0.0722])
        r["lum_p20"], r["lum_p80"] = float(np.percentile(lum, 20)), float(np.percentile(lum, 80))
        # face skin under the same light, for white balance (stage/indoor lighting)
        skin = cv2.erode((seg == SEG_FACE_SKIN).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if skin.sum() > 100:
            r["skin_rgb_median"] = np.median(img[skin][:, ::-1].astype(np.float32) / 255, 0).tolist()
    return r


def measure(subject: Path):
    rows = []
    for jpg in sorted((subject / "hair_crops").glob("*/*.jpg")):
        seg = cv2.imread(str(jpg.with_name(jpg.stem + "_seg.png")), cv2.IMREAD_GRAYSCALE)
        kp = np.load(jpg.with_name(jpg.stem + "_kp.npy"))
        img = cv2.imread(str(jpg))
        if seg is None or img is None:
            continue
        r = measure_crop(img, seg, kp)
        if r:
            r["file"] = str(jpg.relative_to(subject))
            rows.append(r)
    return rows


# Typical skin colour in linear RGB, normalised to mean 1 (sRGB about (0.80, 0.62, 0.52)).
SKIN_REF_LINEAR = np.array([0.604, 0.343, 0.235]) / np.mean([0.604, 0.343, 0.235])


def _srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def summarize(rows, body_height_m=1.7):
    torso_m = 0.29 * body_height_m  # shoulder line to hip line, adult average
    s = {"n_crops": len(rows), "views": {v: sum(r["view"] == v for r in rows)
                                         for v in ("front", "side", "back")}}
    with_hair = [r for r in rows if r.get("hair_px", 0) > 0]
    s["hair_visible_frac"] = len(with_hair) / max(len(rows), 1)
    if with_hair:
        # back/side views show the full length; front views hide it behind the head
        long_views = [r["bottom_rel"] for r in with_hair if r["view"] != "front"] or \
                     [r["bottom_rel"] for r in with_hair]
        s["bottom_below_shoulder_m"] = float(np.percentile(long_views, 75)) * torso_m
        # From the front, hair beside the face shows short vs. long unambiguously;
        # from behind, short hair still reaches the nape, which looks like length.
        fronts = [r["bottom_rel"] for r in with_hair if r["view"] == "front"]
        if len(fronts) >= 3:
            s["front_bottom_below_shoulder_m"] = float(np.median(fronts)) * torso_m
        s["crown_hair_frac"] = float(np.median([r["crown_hair_frac"] for r in with_hair]))
        s["ear_below_shoulder_m"] = float(np.median([r["ear_rel"] for r in rows])) * torso_m
        s["mouth_below_shoulder_m"] = float(np.median([r["mouth_rel"] for r in rows])) * torso_m
        s["facial_hair_frac"] = float(np.mean([r.get("facial_hair_px", 0) > 0 for r in rows]))
        s["head_top_below_shoulder_m"] = float(np.median([r["head_top_rel"] for r in rows])) * torso_m
        w = [r["width_ratio"] for r in with_hair if "width_ratio" in r]
        if w:
            s["width_ratio"] = float(np.median(w))
        b = [r["bangs_frac"] for r in with_hair if "bangs_frac" in r]
        if b:
            s["bangs_frac"] = float(np.median(b))
        cols, balanced = [], 0
        for r in with_hair:
            if "rgb_median" not in r:
                continue
            c = _srgb_to_linear(r["rgb_median"])
            if "skin_rgb_median" in r:
                # Skin chromaticity varies far less between people than lighting does
                # between shots: scale channels so the skin's ratio matches a typical one.
                sk = _srgb_to_linear(r["skin_rgb_median"]) + 1e-4
                gain = SKIN_REF_LINEAR / (sk / sk.mean())
                c = c * gain / gain.mean()
                balanced += 1
            cols.append(c)
        if cols:
            lin = np.clip(np.median(np.array(cols), 0), 0, 1)
            srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
            s["white_balanced_crops"] = balanced
            lum = float(lin @ [0.2126, 0.7152, 0.0722])
            s["color_srgb"] = srgb.round(4).tolist()
            s["color_linear"] = lin.round(4).tolist()
            s["melanin"] = float(np.clip(1.0 - 1.4 * np.sqrt(lum), 0, 1))
            r_, g_ = lin[0], lin[1]
            s["melanin_redness"] = float(np.clip((r_ - g_) / (r_ + g_ + 1e-3) * 1.5, 0, 1))
            s["highlight_contrast"] = float(np.median(
                [r["lum_p80"] - r["lum_p20"] for r in with_hair if "lum_p80" in r]))
    return s


# ------------------------------------------------------------ Claude description
def describe_with_claude(subject: Path, rows, max_images=6, log=print):
    import anthropic
    from pydantic import BaseModel, Field

    Length = Literal[tuple(LENGTHS)]

    class HairDescription(BaseModel):
        hair_visible: bool = Field(description="False if hair is hidden (hat, hood) in all images")
        length_longest: Length = Field(description="Where the longest strands end")
        length_sides: Length
        top_length_cm: float = Field(description="Approximate strand length on top of the head")
        texture: Literal["straight", "wavy", "curly", "coily"]
        style: Literal["loose", "ponytail", "bun", "braids", "locs", "afro", "buzz_cut",
                       "undercut", "slicked_back", "other"]
        part: Literal["none", "left", "right", "center"] = Field(
            description="Side of the parting from the person's own point of view")
        bangs: Literal["none", "short_straight", "long_straight", "side_swept", "curtain"]
        volume: Literal["flat", "medium", "voluminous"]
        color: str = Field(description="Natural-language hair colour, incl. highlights/dye")
        facial_hair: str
        notes: str = Field(description="Anything else a 3D artist needs to rebuild this hairstyle")

    order = {"back": 0, "side": 1, "front": 2}
    picked, seen = [], {}
    for r in sorted(rows, key=lambda r: (seen.get(r["view"], 0), order[r["view"]])):
        if seen.get(r["view"], 0) < max_images // 2:
            picked.append(r)
            seen[r["view"]] = seen.get(r["view"], 0) + 1
        if len(picked) >= max_images:
            break
    content = []
    for r in picked:
        data = base64.standard_b64encode((subject / r["file"]).read_bytes()).decode()
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": data}})
    content.append({"type": "text", "text": (
        "These crops all show the same person (the one centred in each image) from "
        "different videos and angles. Describe their hairstyle so a 3D artist can "
        "rebuild it as a hair groom in Blender. Judge length from views where it is "
        "visible (back views show length best). Ignore other people.")})
    client = anthropic.Anthropic()
    log(f"asking Claude to describe the hair from {len(picked)} crops...")
    resp = client.beta.messages.parse(
        model="claude-opus-5-5",
        max_tokens=4000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "medium"},
        messages=[{"role": "user", "content": content}],
        output_format=HairDescription,
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        log(f"no description returned (stop_reason={resp.stop_reason})")
        return None
    return resp.parsed_output.model_dump()


# ------------------------------------------------------------ groom parameters
TEXTURE = {  # amplitude (m), period along the strand (m)
    "straight": (0.0, 0.0), "wavy": (0.008, 0.06), "curly": (0.012, 0.025),
    "coily": (0.006, 0.008)}


def groom_params(meas: dict, desc: dict | None):
    g = {"source": "measured" + ("+claude" if desc else "")}
    bottom = meas.get("bottom_below_shoulder_m")
    crown = meas.get("crown_hair_frac", 1.0)
    if desc and desc.get("hair_visible"):
        longest = desc["length_longest"]
        if longest in SHORT_TOP_CM:      # Claude says short: trust it over the masks
            bottom = None
        elif bottom is None:             # no usable masks: use Claude's category
            bottom = LENGTH_BOTTOM_M[longest]
        top_cm = desc["top_length_cm"] or SHORT_TOP_CM.get(longest, 5.0)
        g["top_length_m"] = max(top_cm, 0) / 100
        g["texture"], g["style"], g["part"] = desc["texture"], desc["style"], desc["part"]
        g["bangs"] = desc["bangs"]
        g["volume"] = {"flat": 0.004, "medium": 0.012, "voluminous": 0.03}[desc["volume"]]
        g["notes"] = desc.get("notes", "")
    else:
        g["texture"], g["style"], g["part"] = "straight", "loose", "none"
        g["bangs"] = "short_straight" if meas.get("bangs_frac", 0) > 0.45 else "none"
        wr = meas.get("width_ratio", 1.2)
        g["volume"] = float(np.clip((wr - 1.05) * 0.05, 0.003, 0.04))
        g["top_length_m"] = 0.05
    if crown < 0.25:
        g["style"], g["top_length_m"] = "buzz_cut", min(g.get("top_length_m", 0.01), 0.01)
    # Hair is "short" (strands follow the scalp instead of falling) when, seen from
    # the front, it ends above the mouth (sideburns included), or when its lowest
    # point anywhere is around the ears.
    ear = meas.get("ear_below_shoulder_m", -0.12)
    mouth = meas.get("mouth_below_shoulder_m", ear + 0.05)
    front = meas.get("front_bottom_below_shoulder_m")
    short = bottom is None or bottom < (ear + mouth) / 2 or \
        (front is not None and front < mouth and not (desc and desc.get("hair_visible")))
    g["bottom_below_shoulder_m"] = None if short else float(bottom)
    if meas.get("facial_hair_frac", 0) > 0.5 and not (desc and desc.get("facial_hair")):
        g["notes"] = (g.get("notes", "") + " Facial hair detected (not generated).").strip()
    g["curl_amplitude_m"], g["curl_period_m"] = TEXTURE[g["texture"]]
    g["color_linear"] = meas.get("color_linear", [0.05, 0.03, 0.02])
    g["melanin"] = meas.get("melanin", 0.7)
    g["melanin_redness"] = meas.get("melanin_redness", 0.3)
    g["roughness"] = 0.25 if g["texture"] == "straight" else 0.4
    return g


def run_hair(subject: Path, describe=False, log=print):
    rows = measure(subject)
    if not rows:
        raise RuntimeError("No head crops found; run `add` with some videos first.")
    h = 1.7
    fs = subject / "fit_summary.json"
    if fs.exists():
        h = json.loads(fs.read_text())["height_cm"] / 100
    meas = summarize(rows, h)
    prev = subject / "hair.json"
    desc = None
    if describe:
        desc = describe_with_claude(subject, rows, log=log)
    elif prev.exists():
        desc = json.loads(prev.read_text()).get("description")  # keep an earlier description
    out = {"measured": meas, "description": desc, "groom": groom_params(meas, desc)}
    prev.write_text(json.dumps(out, indent=2))
    log(json.dumps(out["groom"], indent=2))
    return out
