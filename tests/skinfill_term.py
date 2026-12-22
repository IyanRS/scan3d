"""CPU check of the unseen-skin fill (scan3d/skinfill.py): the body painted with a known skin (an overall tone
that changes with height, a redder face, fine detail of 8 mm), only the forearms, hands and head seen. The fill
must keep the seen skin exactly, guess the overall colour elsewhere better than one flat colour would, and give
the unseen skin detail of about the seen skin's strength.

    python tests/skinfill_term.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scan3d.body_model import JOINT_NAMES, SMPLXLite   # noqa: E402
from scan3d.paths import smplx_path                    # noqa: E402
from scan3d.skinfill import fill_skin                  # noqa: E402
from scan3d.texture import load_uv, rasterize_uv       # noqa: E402

model = SMPLXLite(smplx_path("neutral"), num_betas=16)
v = model.v_template.numpy().astype(np.float64)
faces = model.faces
w = model.weights.numpy()
face_uv, _ = load_uv(model, 2048)
T = 1024
fid, bary = rasterize_uv(face_uv, T)
m = fid >= 0
P = np.zeros((T, T, 3))
P[m] = (v[faces[fid[m]]] * bary[m][..., None]).sum(1)
top = w.argmax(1)
name = np.array(JOINT_NAMES)[top]
is_head = np.isin(name, ["head", "jaw", "left_eye", "right_eye"])
seen_v = np.array([n in ("head", "jaw", "left_eye", "right_eye", "neck") or "wrist" in n or "elbow" in n
                   or any(f in n for f in ("index", "middle", "pinky", "ring", "thumb")) for n in name])
headw = np.zeros((T, T))
headw[m] = (w[:, [15, 22, 23, 24]].sum(1)[faces[fid[m]]] * bary[m]).sum(1)

y = P[..., 1]
y0, y1 = v[:, 1].min(), v[:, 1].max()
tone = np.array([0.78, 0.58, 0.48]) + np.array([0.06, 0.04, 0.03]) * np.sin(np.pi * (y - y0) / (y1 - y0))[..., None] \
    + np.array([0.05, -0.02, -0.02]) * headw[..., None]
rng = np.random.default_rng(1)
detail = np.zeros((T, T))
for _ in range(6):
    k = rng.normal(size=3)
    k *= 2 * np.pi / 0.008 / np.linalg.norm(k)
    detail += np.sin(P @ k + rng.uniform(0, 2 * np.pi))
detail = 0.03 * detail / np.sqrt(3)
truth = np.clip(tone + detail[..., None] * np.array([1.0, 0.8, 0.7]), 0, 1) * m[..., None]
cov = np.zeros((T, T))
cov[m] = seen_v[faces[fid[m]]].all(1).astype(float)
out, info, (low, det) = fill_skin(faces, len(v), fid, bary, truth * cov[..., None], cov, exclude=is_head)
ok = True


def check(name, value, limit, above=False):
    global ok
    good = value >= limit if above else value <= limit
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {name}: {value:.3g} ({'at least' if above else 'limit'} {limit:g})")


seen, unseen = m & (cov == 1), m & (cov == 0)
print(f"     {100 * seen.sum() / m.sum():.0f}% of the map seen")
check("seen skin kept, worst change", float(np.abs(out[seen] - truth[seen]).max()), 1e-5)
check("all values finite and in 0..1", float(~np.isfinite(out).all() or out.min() < 0 or out.max() > 1), 0)
e_fill = float(np.abs(low[unseen] - tone[unseen]).mean())
e_flat = float(np.abs(truth[seen].mean(0) - tone[unseen]).mean())
print(f"     overall colour where unseen: error {e_fill:.4f} filled, {e_flat:.4f} with the seen skin's mean colour")
check("overall colour error where unseen", e_fill, 0.04)
check("filled no worse than one flat colour (ratio)", e_fill / e_flat, 1.0)
ratio = info["detail_std_filled"] / max(info["detail_std_seen"], 1e-9)
check("detail strength, filled / seen", ratio, 0.7, above=True)
check("detail strength, filled / seen (upper)", ratio, 1.3)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
