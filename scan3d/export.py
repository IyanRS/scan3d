"""Export the fitted body for Blender (and anything that reads OBJ)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from .body_model import JOINT_NAMES, SMPLXLite
from .paths import smplx_path


def circumference(verts, faces, y):
    """Perimeter of the mesh cross-section at height y (largest loop, i.e. the
    torso at waist/hip height; arms are separate loops and get ignored)."""
    v = verts[faces]                                   # (F,3,3)
    d = v[..., 1] - y
    segs = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        m = (d[:, a] * d[:, b]) < 0
        t = d[m, a] / (d[m, a] - d[m, b])
        segs.append(v[m, a] + (v[m, b] - v[m, a]) * t[:, None])
    pts = np.concatenate(segs, 0)[:, [0, 2]]
    if len(pts) < 10:
        return 0.0
    # cluster into loops by x-z proximity, keep the loop around the body axis
    from scipy.spatial import ConvexHull
    centre = np.median(pts, 0)
    near = pts[np.linalg.norm(pts - centre, axis=1) < 0.25]
    if len(near) < 4:
        return 0.0
    hull = ConvexHull(near)                            # tape-measure style
    return float(hull.area)                            # 2D hull "area" is the perimeter


def run_export(subject: Path, out_dir: Path | None = None, log=print):
    fit = torch.load(subject / "fit.pt", weights_only=False)
    model = SMPLXLite(smplx_path(fit["gender"]), num_betas=len(fit["betas"]))
    betas = torch.as_tensor(fit["betas"])[None]
    v, j = model.shaped(betas)
    v, j = v[0].numpy().copy(), j[0].numpy().copy()
    if fit.get("offsets") is not None:
        v += fit["offsets"]
    ground = v[:, 1].min()  # stand on the ground (y=0)
    v[:, 1] -= ground
    j[:, 1] -= ground
    out_dir = out_dir or subject / "export"
    out_dir.mkdir(parents=True, exist_ok=True)

    W = model.weights.numpy()
    top = np.argsort(-W, 1)[:, :4]                    # 4 strongest joints per vertex
    tw = np.take_along_axis(W, top, 1)
    tw /= tw.sum(1, keepdims=True)
    np.savez_compressed(out_dir / "body.npz", vertices=v.astype(np.float32),
                        faces=model.faces.astype(np.int32), joints=j.astype(np.float32),
                        parents=model.parents.astype(np.int32),
                        joint_names=np.array(JOINT_NAMES), skin_joints=top.astype(np.int16),
                        skin_weights=tw.astype(np.float32), betas=fit["betas"],
                        gender=fit["gender"])
    with open(out_dir / "body.obj", "w") as f:
        f.write("# scan3d body, metres, Y up\n")
        f.writelines(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v)
        f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in model.faces)

    jn = {n: i for i, n in enumerate(JOINT_NAMES)}
    meas = {
        "height_cm": round(float(v[:, 1].max()) * 100, 1),
        "shoulder_width_cm": round(float(np.linalg.norm(j[jn["left_shoulder"]] - j[jn["right_shoulder"]])) * 100, 1),
        "inseam_cm": round(float(j[jn["left_hip"], 1]) * 100, 1),
        "chest_cm": round(circumference(v, model.faces, float(j[jn["spine3"], 1]) + 0.02) * 100, 1),
        "waist_cm": round(circumference(v, model.faces, float(j[jn["spine1"], 1])) * 100, 1),
        "hips_cm": round(circumference(v, model.faces, float(j[jn["pelvis"], 1]) - 0.06) * 100, 1),
        "note": "Estimates from monocular video; absolute size depends on the height prior "
                "unless --height was given to `fit`.",
    }
    (out_dir / "measurements.json").write_text(json.dumps(meas, indent=2))
    hair = subject / "hair.json"
    if hair.exists():
        shutil.copy(hair, out_dir / "hair.json")
    log(f"exported to {out_dir}")
    log(json.dumps(meas, indent=2))
    return out_dir
