"""Where each shot's eyes look: a disc of true iris size is turned over the eyeball until it covers the dark disc in the
photo, inside the opening the lids leave. Both eyes look the same way (whatever they look at is far off)."""
import cv2
import numpy as np
import torch

from .common import BALL, CURVE, EPS, IRIS, KP_UP, State, lids_of, lin
from .lids import rig_of, with_lids

IRIS_MM = 5.85                                       # radius of an average iris
YAW, PIT = np.radians(np.arange(-44, 45, 2.)), np.radians(np.arange(-30, 31, 2.))


def axis(y, p):
    return np.stack([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)], -1)


def patch(s, rig, C2, i, e, im=None, res=.25, half=(17, 11)):
    """The eye seen square on to the picture at res mm: log brightness (h,w,3), which way the eyeball points at each pixel (head
    space), depth inside the lid opening in mm (negative outside)."""
    if im is None:
        im, k = s.native(i)
    else:
        k = im.shape[0] / 512
    a, b = BALL[e]
    c = C2[i, a:b].mean(0)
    mm = s.mm(e)[i]
    q0 = s.f[i] * c[:2] / c[2] + s.pp[i]
    W, Hh = int(2 * half[0] / res), int(2 * half[1] / res)
    xx, yy = np.meshgrid((np.arange(W) + .5) * res - half[0], (np.arange(Hh) + .5) * res - half[1])
    px = q0 + np.stack([xx, yy], 2) / mm
    A = np.float32([[1 / mm * k * res, 0, ((q0[0] + (-half[0] + res / 2) / mm) + .5) * k - .5],
        [0, 1 / mm * k * res, ((q0[1] + (-half[1] + res / 2) / mm) + .5) * k - .5]])
    src = im.astype(np.float32)
    sc = k / mm * res
    if sc > 1:
        src = cv2.GaussianBlur(src, (0, 0), .4 * sc)
    I = cv2.warpAffine(src, A, (W, Hh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    I = np.log(lin(I[..., ::-1].clip(0, 255) / 255) + EPS)
    # head-space direction
    ray = np.concatenate([(px - s.pp[i]) / s.f[i], np.ones(px.shape[:2] + (1,))], 2)
    ray /= np.linalg.norm(ray, axis=2, keepdims=True)
    r0 = rig.e[e]["r0"]
    bq = ray @ c
    D = bq ** 2 - c @ c + r0 ** 2
    hit = D > 0
    X = ray * (bq - np.sqrt(np.maximum(D, 0)))[..., None] - c
    n = X / r0 @ s.R[i]
    up, lo = CURVE[e]
    q = s.f[i] * C2[i, :, :2] / C2[i, :, 2:] + s.pp[i]
    poly = (q[list(up) + list(lo)[::-1]] - q0) * mm
    poly = ((poly + half) / res - .5)
    m = np.zeros((Hh, W), np.uint8)
    cv2.fillPoly(m, [np.round(poly * 16).astype(np.int32)], 1, shift=4)
    dep = (cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)) * res
    dep[~hit] = -9
    return I, n, dep, poly


def gaze(s, rig, P2, prior=None, ims=None, mm=IRIS_MM, only=None, apart=0.0):
    """(yaw, pitch) of every shot, how sure, and which eyes could be read; with `only`, those shots and their scores.
    apart: how far the two eyeballs' own axes point apart (radians), which is the head model's, not the person's."""
    C2 = s.cam(P2)
    G = np.array([(y, p) for y in YAW for p in PIT])
    ax = {e: torch.tensor(axis(G[:, 0] + (apart / 2 if e == 'L' else -apart / 2), G[:, 1]), dtype=torch.float32)
        for e in 'LR'}
    lim = np.arcsin(mm / 1e3 / rig.e["L"]["r0"])
    best = np.full(s.N, np.nan)
    out = np.zeros((s.N, 2))
    conf = np.zeros(s.N)
    eyes = np.zeros((s.N, 2), bool)
    peak = np.zeros((s.N, 2))
    for i in (range(s.N) if only is None else only):
        T = torch.zeros(len(G))
        for j, e in enumerate("LR"):
            if s.face(e)[i] < .45 or s.kp[i, KP_UP[e], 2].mean() < .5:
                continue
            I, n, dep, _ = patch(s, rig, C2, i, e, None if ims is None else ims[i])
            k = dep > .4
            # under 25 square mm of eye showing
            if k.sum() * .25 ** 2 < 25:
                continue
            # (pixels, candidates)
            v = np.percentile(I[k], 90)
            lum = torch.tensor(np.minimum(I.mean(2)[k], v.mean() if np.ndim(v) else v), dtype=torch.float32)
            N_ = torch.tensor(n[k], dtype=torch.float32)
            w = torch.tensor(np.clip(dep[k] / 1.5, 0, 1), dtype=torch.float32)
            an = torch.acos((N_ @ ax[e].T).clamp(-1, 1))
            disc = ((lim - an) / .06 + .5).clamp(0, 1)
            W = w.sum()
            ml = (w * lum).sum() / W
            sl = ((w * (lum - ml) ** 2).sum() / W).sqrt() + .08
            md = (w[:, None] * disc).sum(0) / W
            sd = ((w[:, None] * (disc - md) ** 2).sum(0) / W).sqrt()
            cor = -((w[:, None] * (disc - md)) * (lum - ml)[:, None]).sum(0) / W / (sl * sd.clamp_min(.12))
            ri, ro = ((an > lim - .13) & (an < lim - .02)).float() * w[:, None], ((an > lim + .02)
                & (an < lim + .13)).float() * w[:, None]
            edge = ((ro * lum[:, None]).sum(0) / ro.sum(0).clamp_min(1) - (ri * lum[:, None]).sum(0)
                / ri.sum(0).clamp_min(1)) * ((ro.sum(0) > 6) & (ri.sum(0) > 6))
            sc = cor + .5 * (edge / sl).clamp(-1, 2) / 2
            T += sc * (W / 700).clamp(max=1) * float(np.clip((s.face(e)[i] - .4) / .45, .05, 1)) * ((sl - .08)
                / .3).clamp(max=1) * 1.3
            eyes[i, j] = True
            peak[i, j] = float(cor.max())
        pr = torch.tensor(((G - (0 if prior is None else prior[i])) ** 2).sum(1)
            / (2 * np.radians(18 if prior is None else 9) ** 2), dtype=torch.float32)
        T = T - .15 * pr * (1 if prior is None else 2)
        b = int(T.argmax())
        best[i] = float(T[b])
        M = T.view(len(YAW), len(PIT))
        u, v_ = divmod(b, len(PIT))
        y, p = G[b]
        if 0 < u < len(YAW) - 1:
            a_, b_, c_ = [float(M[u + t, v_]) for t in (-1, 0, 1)]
            y += .5 * (a_ - c_) / (a_ - 2 * b_ + c_ - 1e-9) * (YAW[1] - YAW[0])
        if 0 < v_ < len(PIT) - 1:
            a_, b_, c_ = [float(M[u, v_ + t]) for t in (-1, 0, 1)]
            p += .5 * (a_ - c_) / (a_ - 2 * b_ + c_ - 1e-9) * (PIT[1] - PIT[0])
        out[i] = y, p
        conf[i] = peak[i].max()
    return (out, conf, eyes) if only is None else (out, conf, best)


def landmark_gaze(s, rig, P2):
    """What the iris landmark says on its own, mean of the eyes that show."""
    C2 = s.cam(P2)
    g = np.full((s.N, 2, 2), np.nan)
    for i in range(s.N):
        for j, e in enumerate("LR"):
            if s.face(e)[i] < .45 or s.kp[i, IRIS[e], 2] < .6:
                continue
            c = C2[i, BALL[e][0]:BALL[e][1]].mean(0)
            ray = np.r_[(s.kp[i, IRIS[e], :2] - s.pp[i]) / s.f[i], 1]
            ray /= np.linalg.norm(ray)
            bq = ray @ c
            D = bq * bq - c @ c + rig.e[e]["r0"] ** 2
            if D > 0:
                n = (ray * (bq - np.sqrt(D)) - c) / rig.e[e]["r0"] @ s.R[i]
                g[i, j] = np.arctan2(n[0], n[2]), np.arcsin(np.clip(n[1], -1, 1))
    return g


FEW = 6                                              # shots with clear eyes that a person's own measures should rest on


def clear(s, conf, eyes, sure=.62):
    """Shots whose gaze was read with confidence, from an eye that is large enough."""
    return np.array([conf[i] > sure and max([1 / s.mm(e)[i] * s.native(i)[1] for j, e in enumerate("LR") if eyes[i, j]]
        or [0]) > 1.4 for i in range(s.N)])


def clearest(conf, eyes, least=.3):
    """The few shots whose eyes were read best, where none are clear."""
    k = np.flatnonzero(eyes.any(1) & (conf > least))
    return np.sort(k[np.argsort(-conf[k])[:FEW]])


def calibrate(s, rig, P2):
    """From the frames where the eyes show clearly: the size of this person's iris, and how to turn the network's iris points into
    directions. Where too few do, the clearest there are; with hardly any, what is usual."""
    usual = np.radians(12)
    g, conf, eyes = gaze(s, rig, P2, apart=usual)
    ok = np.flatnonzero(clear(s, conf, eyes))
    if len(ok) < FEW:
        ok = clearest(conf, eyes)
        print(f"few clear eyes: using the {len(ok)} best")
    both = [i for i in ok if eyes[i].all()]
    if len(ok) < 3 or not both:
        print("too few eyes to measure this person's: average ones instead")
        return 5.85, np.array([[1., 0.], [1., 0.]]), usual
    aps = np.radians(np.arange(-8, 33, 4.))
    Q = np.array([gaze(s, rig, P2, apart=a_, only=both)[2][both] for a_ in aps]).mean(1)
    j = int(Q.argmax())
    apart = aps[j] + (np.radians(4) * .5 * (Q[j - 1] - Q[j + 1]) / (Q[j - 1] - 2 * Q[j] + Q[j + 1]) if 0 < j
        < len(aps) - 1 else 0)
    print('eyes apart: from', len(both), 'frames, score', dict(zip(np.degrees(aps).round().astype(int).tolist(),
        Q.round(3).tolist())), '->', round(float(np.degrees(apart)), 1), 'deg; eyeball centres apart mm',
        round(float(np.linalg.norm(s.X[BALL['L'][0]:BALL['L'][1]].mean(0) - s.X[BALL['R'][0]:BALL['R'][1]].mean(0)))
        * 1e3, 1))
    mms = np.arange(4.6, 6.7, .3)
    T = np.array([gaze(s, rig, P2, mm=m, only=ok, apart=apart)[2][ok] for m in mms]).mean(1)
    j = int(T.argmax())
    mm = mms[j]
    if 0 < j < len(mms) - 1:
        mm += .3 * .5 * (T[j - 1] - T[j + 1]) / (T[j - 1] - 2 * T[j] + T[j + 1])
    g, conf, _ = gaze(s, rig, P2, mm=mm, only=ok, apart=apart)
    m = np.nanmean(landmark_gaze(s, rig, P2)[ok], 1)
    k = ~np.isnan(m).any(1)
    W = []
    for a in (0, 1):
        A = np.stack([m[k, a], np.ones(k.sum())], 1)
        y = g[ok][k, a]
        w = np.ones(len(y))
        for _ in range(20):
            x = np.linalg.solve((A * w[:, None]).T @ A + np.diag([.05, 1e-3]), (A * w[:, None]).T @ y + [.05, 0])
            w = 1 / (1 + ((y - A @ x) / np.radians(5)) ** 2)
        W.append(x)
    print("clear frames", len(ok), "score by iris radius", dict(zip(mms.round(1), T.round(3))), "-> radius mm",
        round(float(mm), 2))
    print("network points to directions: slope, shift deg", [(round(x[0], 2), round(np.degrees(x[1]), 1)) for x in W],
        "left after deg", [np.degrees(np.median(np.abs(g[ok][k, a] - (m[k, a] * W[a][0] + W[a][1])))).round(
        1) for a in (0, 1)])
    return float(mm), np.array(W), float(apart)


def fit_gaze(sub):
    """eyecal.npz (iris size, eye axes) from the fitted shots, then eyegaze_fit.npz and eyegaze_held.npz."""
    for tag in ("fit", "held"):
        s = State(sub, tag)
        rig = rig_of(s)
        P2 = with_lids(s, rig, lids_of(s))
        if tag == "fit":
            mm, W, apart = calibrate(s, rig, P2)
            np.savez(s.H / "eyecal.npz", mm=mm, W=W, apart=apart)
        m = np.nanmean(landmark_gaze(s, rig, P2), 1)
        m = np.where(np.isnan(m), np.nanmedian(m, 0) if (~np.isnan(m)).any(0).all() else 0., m)
        prior = m * W[:, 0] + W[:, 1]
        g, conf, eyes = gaze(s, rig, P2, prior=prior, mm=mm, apart=apart)
        g[~eyes.any(1)] = prior[~eyes.any(1)]
        np.savez(s.H / f"eyegaze_{tag}.npz", names=s.names, gaze=g, conf=conf, eyes=eyes)
        print(f"{tag}: eyes read in {eyes.any(1).sum()} of {s.N} shots, clearly in {clear(s, conf, eyes).sum()}")
