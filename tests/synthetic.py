"""End-to-end test without the licensed SMPL-X files or real videos.

Builds a crude capsule "humanoid" in the SMPL-X npz layout, renders synthetic
observations of it (keypoints, 3D landmarks, part masks with clothes and hair
that enlarge the silhouette) from random poses and viewpoints, then runs the
real fit / hair / export code and checks that the hidden body shape is
recovered.

    python tests/synthetic.py            # build + fit + hair + export
    python tests/synthetic.py --blender  # ... and build the .blend headless
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "_synthetic"
os.environ["SCAN3D_SMPLX_DIR"] = str(OUT / "smplx")
os.environ["SCAN3D_SUBJECTS"] = str(OUT / "subjects")
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scan3d.body_model import J, JOINT_NAMES, SMPLXLite  # noqa: E402
from scan3d.body_fit import CORR, MP_IDX, model_points  # noqa: E402
from scan3d.observe import CROP, HEAD_CROP, crop_square, square_box  # noqa: E402

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15]
for wrist in (20, 21):
    base = len(PARENTS)
    for f in range(5):
        PARENTS += [wrist, base + 3 * f, base + 3 * f + 1]

JP = {  # rest joint positions (m), SMPL-X frame
    "pelvis": (0, .95, 0), "left_hip": (.09, .88, 0), "right_hip": (-.09, .88, 0),
    "spine1": (0, 1.05, 0), "left_knee": (.1, .5, 0), "right_knee": (-.1, .5, 0),
    "spine2": (0, 1.18, 0), "left_ankle": (.1, .09, -.02), "right_ankle": (-.1, .09, -.02),
    "spine3": (0, 1.3, 0), "left_foot": (.1, .02, .11), "right_foot": (-.1, .02, .11),
    "neck": (0, 1.5, 0), "left_collar": (.07, 1.44, 0), "right_collar": (-.07, 1.44, 0),
    "head": (0, 1.58, .01), "left_shoulder": (.18, 1.43, 0), "right_shoulder": (-.18, 1.43, 0),
    "left_elbow": (.45, 1.43, 0), "right_elbow": (-.45, 1.43, 0),
    "left_wrist": (.7, 1.43, 0), "right_wrist": (-.7, 1.43, 0),
    "jaw": (0, 1.6, .05), "left_eye": (.032, 1.67, .07), "right_eye": (-.032, 1.67, .07),
}
# capsules: (start joint, end point, radius, skinning joint, part label)
SKIN, CLOTH = 2, 4


def capsule(a, b, r, rings=10, segs=14):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax = b - a
    L = np.linalg.norm(ax)
    ax /= L
    t = np.cross(ax, [0, 0, 1.0]) if abs(ax[2]) < .9 else np.cross(ax, [1.0, 0, 0])
    t /= np.linalg.norm(t)
    u = np.cross(ax, t)
    V, F = [], []
    for i in range(rings + 1):
        s = i / rings
        rr = r * (0.85 + 0.15 * np.sin(np.pi * s))
        for j in range(segs):
            th = 2 * np.pi * j / segs
            V.append(a + ax * L * s + rr * (np.cos(th) * t + np.sin(th) * u))
    for i in range(rings):
        for j in range(segs):
            p, q = i * segs + j, i * segs + (j + 1) % segs
            F += [[p, q, p + segs], [q, q + segs, p + segs]]
    V.append(a); V.append(b)  # caps
    ca, cb = len(V) - 2, len(V) - 1
    for j in range(segs):
        F.append([ca, (j + 1) % segs, j])
        F.append([cb, rings * segs + j, rings * segs + (j + 1) % segs])
    axis_pts = [a + ax * L * (i / rings) for i in range(rings + 1) for _ in range(segs)] + [a, b]
    return np.array(V), np.array(F), np.array(axis_pts)


def build_model():
    P = {k: np.array(v, float) for k, v in JP.items()}
    parts = [
        ("pelvis", P["pelvis"] - [0, .05, 0], P["spine2"], .15, "pelvis", CLOTH),
        ("spine3", P["spine2"], P["neck"] - [0, .04, 0], .16, "spine3", CLOTH),
        ("neck", P["neck"] - [0, .05, 0], P["head"], .05, "neck", SKIN),
        ("head", P["head"] + [0, .06, 0], P["head"] + [0, .061, 0], .105, "head", SKIN),
    ]
    for s in ("left", "right"):
        parts += [
            (f"{s}_hip", P[f"{s}_hip"], P[f"{s}_knee"], .075, f"{s}_hip", CLOTH),
            (f"{s}_knee", P[f"{s}_knee"], P[f"{s}_ankle"], .055, f"{s}_knee", SKIN),
            (f"{s}_ankle", P[f"{s}_ankle"] - [0, .06, .05], P[f"{s}_foot"] + [0, -.0, .06], .045, f"{s}_ankle", SKIN),
            (f"{s}_shoulder", P[f"{s}_shoulder"] - (P[f"{s}_shoulder"] - P[f"{s}_collar"]) * .5, P[f"{s}_elbow"], .05, f"{s}_shoulder", CLOTH),
            (f"{s}_elbow", P[f"{s}_elbow"], P[f"{s}_wrist"], .04, f"{s}_elbow", SKIN),
            (f"{s}_wrist", P[f"{s}_wrist"], P[f"{s}_wrist"] + (P[f"{s}_wrist"] - P[f"{s}_elbow"]) * .7, .035, f"{s}_wrist", SKIN),
        ]
    Vs, Fs, Ax, Wj, Lab = [], [], [], [], []
    off = 0
    for name, a, b, r, jn, lab in parts:
        if name == "head":  # sphere
            c = P["head"] + [0, .07, .0]
            th, ph = np.meshgrid(np.linspace(0, np.pi, 16), np.linspace(0, 2 * np.pi, 24, endpoint=False), indexing="ij")
            V = c + .105 * np.stack([np.sin(th) * np.sin(ph), np.cos(th), np.sin(th) * np.cos(ph) * 1.1], -1).reshape(-1, 3)
            F = []
            for i in range(15):
                for j in range(24):
                    p, q = i * 24 + j, i * 24 + (j + 1) % 24
                    F += [[p, p + 24, q], [q, p + 24, q + 24]]
            V, F, A = V, np.array(F), np.repeat(c[None], len(V), 0)
        else:
            V, F, A = capsule(a, b, r)
        Vs.append(V); Fs.append(F + off); Ax.append(A)
        Wj += [J[jn]] * len(V); Lab += [lab] * len(V)
        off += len(V)
    V, F, A = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Ax)
    nv = len(V)
    W = np.zeros((nv, 55)); W[np.arange(nv), Wj] = 1
    Jpos = np.zeros((55, 3))
    for k, v in P.items():
        Jpos[J[k]] = v
    for i in range(25, 55):  # finger joints near the wrists
        Jpos[i] = Jpos[PARENTS[i]] + [.03 * np.sign(Jpos[PARENTS[i]][0] + 1e-9), 0, 0]
    # J_regressor: each joint = weighted mean of its 8 nearest vertices, plus the
    # exact residual so the rest joints match JP for betas=0
    Jreg = np.zeros((55, nv))
    for i in range(55):
        d = np.linalg.norm(V - Jpos[i], axis=1)
        nn = np.argsort(d)[:8]
        Jreg[i, nn] = 1 / 8
    # shape directions (16): scale, girth, leg length, arm length, shoulder width, belly ...
    rad = V - A
    sd = np.zeros((nv, 3, 16))
    sd[:, :, 0] = V * [0, .08, 0] + [0, 0, 0]                    # height
    sd[:, :, 1] = rad * 0.25                                     # overall girth
    legs = np.isin(Wj, [J["left_hip"], J["right_hip"], J["left_knee"], J["right_knee"], J["left_ankle"], J["right_ankle"]])
    sd[:, 1, 2] = np.where(legs, (V[:, 1] - .95) * .12, 0)       # leg length
    sd[:, 1, 2] += np.where(~legs, -0.0, 0)
    arms = np.isin(Wj, [J[f"{s}_{p}"] for s in ("left", "right") for p in ("shoulder", "elbow", "wrist")])
    sd[:, 0, 3] = np.where(arms, V[:, 0] * .1, 0)                # arm length
    torso = np.isin(Wj, [J["pelvis"], J["spine3"]])
    sd[:, :, 4] = np.where(torso[:, None], rad * [0.3, 0, 0.5], 0)  # belly / chest depth
    rng = np.random.default_rng(1)
    for k in range(5, 16):
        sd[:, :, k] = rad * rng.normal(0, .03, 3)
    np.savez(OUT / "smplx" / "SMPLX_NEUTRAL.npz", v_template=V, f=F, J_regressor=Jreg,
             weights=W, kintree_table=np.stack([PARENTS, np.arange(55)]),
             shapedirs=sd, posedirs=np.zeros((nv, 3, 486)))
    return np.array(Lab)


def render(model, labels, betas, n_frames, rng, subject):
    from scipy.spatial.transform import Rotation as Rot
    W, H, f = 1920, 1080, 0.9 * 1920
    b = torch.tensor(betas, dtype=torch.float32)[None]
    rec = {k: [] for k in ("frame", "sq", "kp", "world", "seg", "image")}
    hair_dir = subject / "hair_crops" / "synth"
    hair_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_frames):
        yaw = rng.uniform(-np.pi, np.pi)
        go = Rot.from_euler("y", yaw) * Rot.from_euler("x", np.pi)  # camera frame, y down
        pose = np.zeros((21, 3))
        for jn, s in (("left_shoulder", 1), ("right_shoulder", -1)):
            pose[J[jn] - 1] = [0, 0, -s * rng.uniform(0.6, 1.2)]  # arms down-ish
        for jn in ("left_elbow", "right_elbow"):
            pose[J[jn] - 1] = [0, rng.uniform(-.6, .1), 0]
        for jn in ("left_knee", "right_knee"):
            pose[J[jn] - 1] = [rng.uniform(0, .5), 0, 0]
        pose[J["left_hip"] - 1] = [rng.uniform(-.4, .2), 0, 0]
        transl = np.array([rng.uniform(-.6, .6), 0.9 + rng.uniform(-.15, .15), rng.uniform(3.0, 5.0)])
        out = model(b, torch.tensor(go.as_rotvec(), dtype=torch.float32)[None],
                    torch.tensor(pose, dtype=torch.float32)[None],
                    torch.tensor(transl, dtype=torch.float32)[None])
        V = out.vertices[0].numpy()
        Pm = model_points(model, out)[0].numpy()
        uvV = V[:, :2] / V[:, 2:] * f + [W / 2, H / 2]
        uvP = Pm[:, :2] / Pm[:, 2:] * f + [W / 2, H / 2]
        kp = np.zeros((33, 3), np.float32); world = np.zeros((33, 3), np.float32)
        kp[MP_IDX, :2] = uvP + rng.normal(0, 2.0, uvP.shape)
        kp[MP_IDX, 2] = 0.95
        mid_hip = (Pm[[c[0] for c in CORR].index(23)] + Pm[[c[0] for c in CORR].index(24)]) / 2
        world[MP_IDX] = Pm - mid_hip
        x0, y0 = uvV.min(0); x1, y1 = uvV.max(0)
        sq = square_box(x0, y0, x1, y1)
        S = CROP
        c = (uvV - sq[:2]) / (sq[2] - sq[0]) * S
        seg = np.zeros((S, S), np.uint8)
        # paint back-to-front by depth so nearer parts win
        order = np.argsort(-V[:, 2])
        for k in order:
            lab = labels[k]
            r = 5 if lab == CLOTH else 3  # clothes enlarge the silhouette
            cv2.circle(seg, tuple(c[k].astype(int)), r, int(lab), -1)
        # hair: pixels around the top/back of the head
        head = np.where(model.weights[:, J["head"]].numpy() > .5)[0]
        top = head[V[head, 1] < np.percentile(V[head, 1], 55)]  # upper part (y down)
        for k in top:
            cv2.circle(seg, tuple(c[k].astype(int)), 5, 1, -1)
        img = np.zeros((S, S, 3), np.uint8)
        img[seg == SKIN] = (120, 150, 200); img[seg == CLOTH] = (160, 80, 40); img[seg == 1] = (30, 50, 90)
        img[seg == 3] = (120, 150, 200)
        rec["frame"].append(i); rec["sq"].append(sq); rec["kp"].append(kp); rec["world"].append(world)
        rec["seg"].append(seg); rec["image"].append(cv2.imencode(".jpg", img)[1])
        # head crop for hair measurement
        sh = (kp[11, :2] + kp[12, :2]) / 2; hp = (kp[23, :2] + kp[24, :2]) / 2
        T = np.linalg.norm(sh - hp)
        cc = (kp[0, :2] * .6 + sh * .4) + [0, .25 * T]
        box = np.array([cc[0] - .75 * T, cc[1] - .75 * T, cc[0] + .75 * T, cc[1] + .75 * T])
        full = np.zeros((H, W), np.uint8)
        fullimg = np.zeros((H, W, 3), np.uint8)
        big = cv2.resize(seg, (int(sq[2] - sq[0]),) * 2, interpolation=cv2.INTER_NEAREST)
        bigimg = cv2.resize(img, (int(sq[2] - sq[0]),) * 2, interpolation=cv2.INTER_NEAREST)
        canvas = np.zeros((H + 4000, W + 4000), np.uint8); canvasi = np.zeros((H + 4000, W + 4000, 3), np.uint8)
        ox, oy = int(sq[0]) + 2000, int(sq[1]) + 2000
        canvas[oy:oy + big.shape[0], ox:ox + big.shape[1]] = big
        canvasi[oy:oy + big.shape[0], ox:ox + big.shape[1]] = bigimg
        full, fullimg = canvas[2000:2000 + H, 2000:2000 + W], canvasi[2000:2000 + H, 2000:2000 + W]
        hseg = crop_square(full, box, HEAD_CROP); himg = crop_square(fullimg, box, HEAD_CROP)
        kpc = kp.copy(); kpc[:, :2] = (kp[:, :2] - box[:2]) / ((box[2] - box[0]) / HEAD_CROP)
        if yaw > np.pi * 0.6 or yaw < -np.pi * 0.6:
            kpc[[0, 2, 5], 2] = 0.1  # back view: face not visible
        cv2.imwrite(str(hair_dir / f"{i:06d}.jpg"), himg)
        cv2.imwrite(str(hair_dir / f"{i:06d}_seg.png"), hseg)
        np.save(hair_dir / f"{i:06d}_kp.npy", kpc)
    obs = subject / "obs"; obs.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(obs / "synth.npz", frame=np.array(rec["frame"]), sq=np.stack(rec["sq"]),
                        kp=np.stack(rec["kp"]), world=np.stack(rec["world"]), seg=np.stack(rec["seg"]),
                        image=np.array(rec["image"], dtype=object), size=np.array([W, H]), fps=np.array(30.0))


def main():
    import shutil
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "smplx").mkdir(parents=True)
    labels = build_model()
    model = SMPLXLite(OUT / "smplx" / "SMPLX_NEUTRAL.npz", num_betas=16)
    rng = np.random.default_rng(3)
    true_betas = np.zeros(16, np.float32)
    true_betas[:5] = [1.5, -1.0, 1.0, 0.8, 1.2]
    subject = OUT / "subjects" / "synth"
    render(model, labels, true_betas, 40, rng, subject)
    true_h = float(model.height(torch.tensor(true_betas)[None])[0])
    print(f"true height {true_h * 100:.1f} cm, mean-shape height "
          f"{float(model.height(torch.zeros(1, 16))[0]) * 100:.1f} cm")

    from scan3d.body_fit import run_fit
    from scan3d.export import run_export
    from scan3d.hair import run_hair
    # Monocular video cannot see absolute scale (bigger + farther = same image),
    # so give the true height as a user would with `fit --height`.
    res = run_fit(subject, iters=300, height_cm=true_h * 100)
    err = np.abs(res["betas"][:5] - true_betas[:5])
    print("true betas[:5]", true_betas[:5])
    print("fit  betas[:5]", np.round(res["betas"][:5], 2))
    print(f"height error {abs(res['height_m'] - true_h) * 100:.1f} cm, beta errors {np.round(err, 2)}")
    # Shape directions overlap, so compare surfaces, not betas: mean vertex
    # distance to the true rest-pose body, vs a baseline that only knows height.
    def rest(b):
        return model.shaped(torch.as_tensor(b, dtype=torch.float32)[None])[0][0].numpy()
    v_true = rest(true_betas)
    base = np.zeros(16, np.float32)
    lo, hi = -5.0, 5.0
    for _ in range(40):  # height-only baseline: solve beta0 for the true height
        base[0] = (lo + hi) / 2
        if float(model.height(torch.tensor(base)[None])[0]) < true_h:
            lo = base[0]
        else:
            hi = base[0]
    e_fit = np.linalg.norm(rest(res["betas"]) - v_true, axis=1).mean() * 100
    e_base = np.linalg.norm(rest(base) - v_true, axis=1).mean() * 100
    print(f"surface error: fit {e_fit:.2f} cm vs height-only baseline {e_base:.2f} cm")
    # warm-started refit (what happens when more videos are added)
    res2 = run_fit(subject, iters=100, height_cm=true_h * 100)
    e_fit2 = np.linalg.norm(rest(res2["betas"]) - v_true, axis=1).mean() * 100
    print(f"surface error after warm-started refit: {e_fit2:.2f} cm")
    run_hair(subject)
    exp = run_export(subject)
    ok = (abs(res["height_m"] - true_h) < 0.02 and np.median(res["residual"]) < 0.02
          and e_fit < 0.6 * e_base and e_fit2 <= e_fit + 0.2)
    print("SYNTHETIC TEST", "PASSED" if ok else "FAILED")
    if "--blender" in sys.argv:
        blender = r"D:\SteamLibrary\steamapps\common\Blender\blender.exe"
        subprocess.run([blender, "--background", "--factory-startup", "--python",
                        str(ROOT / "blender" / "import_scan.py"), "--", str(exp)], check=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
