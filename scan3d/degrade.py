"""Make a clean image look like old broadcast or phone footage, in known amounts.

The benchmark feeds the pipeline photos whose 3D truth is known, after this module has done to them what a
camera, a broadcast chain and a remaster do to real footage. Each effect is one parameter, so a sweep can
show which one breaks which stage. Everything is seeded and repeatable.

Order (roughly the physical chain):
  lens blur (Gaussian, pixels at the output scale) -> motion blur -> resize to the output scale
  -> sensor noise (signal-dependent shot noise + read noise, in linear light) -> white balance and gamma
  -> 8-bit clipping -> chroma subsampling (4:2:0) -> interlacing (field-doubled lines)
  -> lossy coding (JPEG, or H.264 / MPEG-2 through ffmpeg) -> sharpening (unsharp mask, as remasters do)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, asdict, replace

import cv2
import numpy as np


@dataclass(frozen=True)
class Degrade:
    scale: float = 1.0          # output size / input size (applied after the blurs, which are in output px)
    blur: float = 0.0           # lens / focus blur, Gaussian sigma in output px
    motion: float = 0.0         # motion blur length in output px
    motion_angle: float = 0.0   # degrees
    shot: float = 0.0           # shot-noise strength: sigma = shot * sqrt(linear value)
    read: float = 0.0           # read noise sigma (0..1 linear)
    gain: tuple = (1.0, 1.0, 1.0)   # white balance gains (R, G, B), linear
    exposure: float = 1.0       # linear multiplier before clipping
    gamma: float = 1.0          # extra display gamma on top of sRGB (>1 darker mid-tones)
    chroma420: bool = False     # halve colour resolution, as video does
    interlace: bool = False     # keep one field and double its lines
    jpeg: int = 0               # JPEG quality (0: off)
    codec: str = ""             # "h264" or "mpeg2" through ffmpeg (single intra frame)
    crf: int = 23               # H.264 quality (higher = worse)
    bitrate: str = "4M"         # MPEG-2 bitrate for a 1440x1080-ish frame
    sharpen: float = 0.0        # unsharp-mask amount
    sharpen_sigma: float = 1.5  # its radius in output px
    seed: int = 0

    def tag(self) -> str:
        d, z = asdict(self), asdict(Degrade())
        return "_".join(f"{k}{v}" for k, v in d.items() if v != z[k] and k != "seed") or "clean"


def _lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def _motion_kernel(length, angle):
    n = max(3, int(np.ceil(length)) | 1)
    k = np.zeros((n, n), np.float32)
    c = n // 2
    a = np.deg2rad(angle)
    for t in np.linspace(-length / 2, length / 2, 4 * n):
        x, y = c + t * np.cos(a), c + t * np.sin(a)
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= x0 + dx < n and 0 <= y0 + dy < n:
                k[y0 + dy, x0 + dx] += w
    return k / k.sum()


def _ffmpeg_roundtrip(bgr, p: Degrade):
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg not found on PATH (needed for codec=h264/mpeg2)")
    h, w = bgr.shape[:2]
    pw, ph = w + (w & 1), h + (h & 1)
    img = cv2.copyMakeBorder(bgr, 0, ph - h, 0, pw - w, cv2.BORDER_REPLICATE)
    with tempfile.TemporaryDirectory() as td:
        src, vid, dst = (os.path.join(td, n) for n in ("in.png", "v.mkv", "out.png"))
        cv2.imwrite(src, img)
        enc = (["-c:v", "libx264", "-crf", str(p.crf), "-pix_fmt", "yuv420p"] if p.codec == "h264"
               else ["-c:v", "mpeg2video", "-b:v", p.bitrate, "-pix_fmt", "yuv420p"])
        subprocess.run([exe, "-y", "-loglevel", "error", "-i", src, *enc, vid], check=True)
        subprocess.run([exe, "-y", "-loglevel", "error", "-i", vid, "-frames:v", "1", dst], check=True)
        out = cv2.imread(dst)
    return out[:h, :w]


def degrade(bgr: np.ndarray, p: Degrade) -> np.ndarray:
    """bgr uint8 -> bgr uint8 at round(size * p.scale)."""
    rng = np.random.default_rng(p.seed)
    x = _lin(bgr[..., ::-1].astype(np.float32) / 255)
    s = p.scale
    if p.blur > 0:                                   # blurs are given in output px: convert to input px
        x = cv2.GaussianBlur(x, (0, 0), p.blur / s)
    if p.motion > 0:
        x = cv2.filter2D(x, -1, _motion_kernel(p.motion / s, p.motion_angle), borderType=cv2.BORDER_REFLECT)
    if s != 1:
        h, w = x.shape[:2]
        x = cv2.resize(x, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    x = x * p.exposure * np.array(p.gain, np.float32)
    if p.shot > 0 or p.read > 0:
        sig = np.sqrt((p.shot ** 2) * np.clip(x, 0, None) + p.read ** 2)
        x = x + rng.standard_normal(x.shape).astype(np.float32) * sig
    y = _srgb(x)
    if p.gamma != 1:
        y = np.clip(y, 0, None) ** p.gamma
    y = np.clip(y, 0, 1)
    out = (y[..., ::-1] * 255 + 0.5).astype(np.uint8)
    if p.chroma420:
        ycc = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
        h, w = out.shape[:2]
        for c in (1, 2):
            ycc[..., c] = cv2.resize(cv2.resize(ycc[..., c], ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA),
                                     (w, h), interpolation=cv2.INTER_LINEAR)
        out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    if p.interlace:
        h, w = out.shape[:2]
        out = cv2.resize(out[0::2], (w, h), interpolation=cv2.INTER_LINEAR)
    if p.jpeg:
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(p.jpeg)])[1], cv2.IMREAD_COLOR)
    if p.codec:
        out = _ffmpeg_roundtrip(out, p)
    if p.sharpen > 0:
        f = out.astype(np.float32)
        out = np.clip(f + p.sharpen * (f - cv2.GaussianBlur(f, (0, 0), p.sharpen_sigma)), 0, 255).astype(np.uint8)
    return out


# Named settings. "broadcast" is a guess at a 1980s broadcast remastered to HD: soft lens, 4:2:0, mild noise,
# MPEG-2, then sharpening. The sweeps vary one parameter at a time around it.
PRESETS = {
    "clean": Degrade(),
    "broadcast": Degrade(blur=0.8, shot=0.02, read=0.004, chroma420=True, codec="mpeg2", bitrate="6M",
                         sharpen=0.6, sharpen_sigma=1.5),
    "phone": Degrade(blur=0.5, shot=0.03, read=0.006, codec="h264", crf=28, sharpen=0.3),
}


def preset(name: str, **kw) -> Degrade:
    return replace(PRESETS[name], **kw)
