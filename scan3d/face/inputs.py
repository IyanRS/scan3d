"""From a subject's videos to a solved head: everything the later stages of the face read. Needs `sapiens` to have run on the videos.

crops     sharp close-ups cut out of the videos (head.py)      head/crops, head/frames.npz, 512 px copies in head/rdf/crops512
network   where every point of the head lands in each crop     stills.npz, preds.npz
marks     lid and iris landmarks, from the full-size frames    crop_kp.npz
masks     bare face skin, and soft outlines and mouth labels   crop_skin.npz, crop_soft.npz
fit       the head's shape, from many shots at once            <fit>.npz

Whole moments are kept out of everything ("held") and only used to judge: a shot next to one that was used proves nothing.
"""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from ..facefit import Model, Pixels
from ..paths import MODELS, ROOT
from .common import BALL, CURVE, MP, SKIN, V0, WORK
from .heads import FIRM, Crops

NET = ROOT / "third_party" / "RealDenseFace"
WEIGHTS = MODELS / "realdenseface" / "weights"
FLAME = MODELS / "flame" / "flame2023.pkl"
KEPT = 5                                             # one moment in this many is only for judging
APART = 2.                                           # seconds without a close-up that end a moment
LONGEST = 20.                                        # seconds after which a moment ends anyway
FIT = "face"                                         # name of the solve
VIEWS = 120
BARE = ("Face_Neck", "Lower_Lip", "Upper_Lip")
FACE = BARE + ("Lower_Teeth", "Upper_Teeth", "Tongue")


def moments(video, t):
    """A number for each shot, the same for shots that belong together. video: which one, t seconds."""
    o = np.lexsort((t, video))
    out = np.zeros(len(t), int)
    k, start = 0, t[o[0]]
    for a, b in zip(o[:-1], o[1:]):
        if video[a] != video[b] or t[b] - t[a] > APART or t[b] - start > LONGEST:
            k, start = k + 1, t[b]
        out[b] = k
    return out


def square(im):
    """A crop in the middle of a black square, 512 px a side."""
    h, w = im.shape[:2]
    s = max(h, w)
    q = np.zeros((s, s, 3), np.uint8)
    q[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = im
    return cv2.resize(q, (512, 512), interpolation=cv2.INTER_AREA if s > 512 else cv2.INTER_CUBIC)


def crops(sub):
    from ..head import pick_frames
    sub = Path(sub)
    if not (sub / "head" / "frames.npz").exists():
        pick_frames(sub)
    fr = np.load(sub / "head" / "frames.npz", allow_pickle=True)
    out = sub / "head" / "rdf" / "crops512"
    out.mkdir(parents=True, exist_ok=True)
    sub.joinpath(*WORK).mkdir(parents=True, exist_ok=True)
    names = [Path(str(c)).name for c in fr["crop"]]
    for n in names:
        cv2.imwrite(str(out / n), square(cv2.imread(str(sub / "head" / "crops" / n))))
    fps = {str(v): cv2.VideoCapture(str(v)).get(cv2.CAP_PROP_FPS) or 25. for v in np.unique(fr["video"])}
    m = moments(fr["video"].astype(str), np.array([f / fps[str(v)] for f, v in zip(fr["frame"], fr["video"])]))
    held = m % KEPT == KEPT // 2
    if not held.any():                               # too little video for that: the last shots, then
        held[-max(len(m) // KEPT, 1):] = len(m) > 1
    (sub.joinpath(*WORK) / "held.txt").write_text("\n".join(n for n, h in zip(names, held) if h), encoding="utf8")
    print(f"{len(names)} close-ups from {m.max() + 1} moments; {held.sum()} of them, from {len(set(m[held]))} moments, only for judging")


def network(sub):
    sub = Path(sub).resolve()
    H = sub.joinpath(*WORK)
    for p in (NET, WEIGHTS, FLAME):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}: see 'Face' in the README for what to get and where it goes")
    # -P: its own folder must stay off the path, where our common.py would hide the network's package of that name
    args = [Path(__file__).with_name("network.py"), sub / "head" / "rdf" / "crops512", H, WEIGHTS, FLAME, H / "held.txt"]
    subprocess.run([sys.executable, "-P", *map(str, args)], cwd=NET, check=True,
        env={**os.environ, "PYTHONPATH": str(NET), "TORCHDYNAMO_DISABLE": "1"})        # compiling needs parts Windows lacks


def names_of(sub):
    return np.load(Path(sub).joinpath(*WORK) / "stills.npz")["frames"].astype(str)


def marks(sub):
    """The landmarks of the frames, carried into the 512 px crops."""
    from ..head import find_landmarks
    sub = Path(sub)
    if not (sub / "head" / "landmarks.npz").exists():
        find_landmarks(sub)
    fr, L = np.load(sub / "head" / "frames.npz", allow_pickle=True), np.load(sub / "head" / "landmarks.npz")
    at = {Path(str(c)).name: i for i, c in enumerate(fr["crop"])}
    names = names_of(sub)
    r = np.array([at[n] for n in names])
    assert (L["frame"][r] == fr["frame"][r]).all(), "head/landmarks.npz is of other frames"
    w, h = fr["w"][r], fr["h"][r]
    side = np.maximum(w, h)
    k = 512 / side
    kp = L["kp"][r].astype(float)
    for a, (o, s) in enumerate((("x0", w), ("y0", h))):
        kp[:, :, a] = (kp[:, :, a] - fr[o][r][:, None] + ((side - s) // 2)[:, None] + .5) * k[:, None] - .5
    np.savez(sub.joinpath(*WORK) / "crop_kp.npz", names=names, kp=kp, noise=L["noise"][r] * k[:, None])


@torch.no_grad()
def masks(sub):
    from ..sapiens import CLASSES, H, W, _model
    sub = Path(sub)
    m = _model("seg", "cuda")
    mean, std = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225]))
    bare, face = ([CLASSES.index(c) for c in s] for s in (BARE, FACE))
    pad = (H - W) // 2
    names = names_of(sub)
    skin, soft, label = [], [], []
    for n in names:
        im = cv2.resize(cv2.imread(str(sub / "head" / "rdf" / "crops512" / n)), (W, W), interpolation=cv2.INTER_CUBIC)
        im = cv2.copyMakeBorder(im, pad, pad, 0, 0, cv2.BORDER_REPLICATE)
        x = torch.as_tensor(im[..., ::-1].copy(), device="cuda").permute(2, 0, 1)[None].float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(pixel_values=(x - mean) / std).logits.float()
        y = torch.nn.functional.interpolate(y, (H, W), mode="bilinear", align_corners=False)[:, :, pad:pad + W]
        skin.append(cv2.resize(torch.isin(y.argmax(1)[0], torch.tensor(bare, device="cuda")).byte().cpu().numpy(), (512, 512),
            interpolation=cv2.INTER_NEAREST) > 0)
        p = torch.nn.functional.interpolate(y.softmax(1), (512, 512), mode="area")[0]
        soft.append((p[face].sum(0) * 255).round().byte().cpu().numpy())
        label.append(p.argmax(0).byte().cpu().numpy())
    del m
    torch.cuda.empty_cache()
    out = sub.joinpath(*WORK)
    np.savez_compressed(out / "crop_skin.npz", names=names, skin=np.stack(skin))
    np.savez_compressed(out / "crop_soft.npz", names=names, face=np.stack(soft), label=np.stack(label))
    print(f"skin on {np.mean(skin):.0%} of the crops")


def bare_face():
    """Points whose outline the masks can be trusted on: the front of the face without the lids, the upper lip (moustaches), the
    temples and the ears."""
    q = (V0 - (V0[slice(*BALL["L"])].mean(0) + V0[slice(*BALL["R"])].mean(0)) / 2) * 1e3
    x, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
    eye = np.hypot((x - 32) / 24, (y + 1) / 13) < 1
    upper = (y < -46) & (y > -66) & (x < 30)
    return SKIN & (np.arange(len(q)) < BALL["L"][0]) & (z > -58) & (x < 73) & (y > -128) & (y < 68) & ~eye & ~upper & ~((x > 53) & (y > 6))


USUAL = 11.                                          # degrees: the lens taken where the pictures do not tell
LENSES = 6., 11., 20., 36.                           # degrees across a head crop: from the far end of a hall to arm's length
SHARP = .35                                          # px: pictures that agree this well can show fine detail and small movements


def common_lens(c, M, s, quiet, most=12):
    """The lens that lets the shots agree best, one for all. The network lays every face out as if filmed from an ordinary
    distance, whatever the true one was; the shape bends to make up for that. The pictures against each other tell. Where they
    are far apart anyway (blurred, badly compressed) a small difference means nothing: the usual lens is left only as far as
    they clearly ask for it."""
    s = s[np.linspace(0, len(s) - 1, min(most, len(s))).astype(int)]
    P, px = Pixels(M, c.pictures(s), masks=c.mask[s]), {}

    def apart(a):
        F = c.fit(M, s, a, 1e6, even_mm=2., bone_mm=.3).run(8)
        d = []
        P.refine(F, F.uv.clone(), 3, quiet=quiet, match=.6, reach=5., log=lambda x: None, tune=lambda f, x: d.append(x))
        px[a] = d[-1]

    for a in LENSES:
        apart(a)
    best = min(px, key=px.get)
    for a in (best / 1.35, best * 1.35):             # closer around the best one
        apart(a)
    a = np.array(sorted(px))
    d = np.array([px[k] for k in a])
    print("shots apart by", ", ".join(f"{p:.2f} px at {k:.0f} deg" for k, p in zip(a, d)))
    x = np.linspace(np.log(a[0]), np.log(a[-1]), 400)
    y = np.interp(x, np.log(a), d)
    good = x[y <= d.min() * (1 + .02 * max(1., d.min() / SHARP))]
    return float(np.exp(np.clip(np.log(USUAL), good[0], good[-1])))


def tune(F, px):
    """How far the pictures are apart decides what is asked of them. Sharp ones: every movement of the face is as large as
    it is in this footage, so that one that never happens cannot take from the shape. Blurred ones: no fine detail."""
    F.W["expr"] = 30. / (F.e ** 2).mean(0).clamp(1 / (1 + 4 * min(1., SHARP / px) ** 2), 1.)
    p = F.m.prior.clone()
    if not hasattr(F, "plain"):
        F.plain = p.clone()
    p[F.m.fine] = F.plain[F.m.fine] * max(1., px / SHARP) ** 4
    F.m.prior = p


def fit(sub, name=FIT, views=VIEWS):
    """<name>.npz: one head for all shots, with every shot's lens, pose and expression."""
    from ..eyes import Lids, together
    from ..silhouette import Outline
    c = Crops(sub)
    H = c.H
    err = np.load(H / "stills.npz")["energy"]
    ok = np.flatnonzero(c.usable & (err <= np.quantile(err[c.usable], .8)))
    s = ok[np.linspace(0, len(ok) - 1, min(views, len(ok))).astype(int)]
    M = Model(MP).add_modes(150)
    ims = c.pictures(s)
    P = Pixels(M, ims, masks=c.mask[s])
    row = lambda z: (lambda o: [o[str(n)] for n in c.names[s]])({str(n): i for i, n in enumerate(z["names"])})
    z = np.load(H / "crop_soft.npz")
    k = row(z)
    out = Outline(M, z["face"][k] / 255., z["label"][k] == 0, images=ims)
    z = np.load(H / "crop_kp.npz")
    k = row(z)
    lids = Lids(M, z["kp"][k], z["noise"][k], (CURVE["L"], CURVE["R"]), weight=5.)
    on = bare_face()
    lens = common_lens(c, M, s, lids.around(6.)) if len(s) > 1 else 8.
    M.add_face_modes()                               # the lens needs no fine detail
    F = c.fit(M, s, lens, FIRM, even_mm=2., bone_mm=.3).run(30)
    F.W["focal"] = 1.                                # from here on the pictures may move each shot's own
    print(f"{len(s)} of {len(ok)} good shots; landings fit to {F.info['rms']:.2f} px, lens {lens:.1f} deg")
    P.refine(F, F.uv.clone(), 5, quiet=lids.around(6.), outline=lambda f: together(out.evidence(f, on, .25), lids.evidence(f)), match=.6,
        reach=5., log=lambda x: print(x, flush=True), tune=tune)
    n = lambda x: x.detach().cpu().numpy()
    np.savez(H / f"{name}.npz", neutral=F.neutral(), faces=n(M.faces), names=c.names[s], fov=np.degrees(2 * np.arctan(256 / n(F.lf.exp()))),
        R=n(F.R), t=n(F.t), b=n(F.b), e=n(F.e), jaw=n(F.jaw), pp=c.pp[s])


STAGES = dict(crops=crops, network=network, marks=marks, masks=masks, fit=fit)
