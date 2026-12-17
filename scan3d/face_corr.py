"""Which SMPL-X vertex each Sapiens 2 face keypoint sits on.

SMPL-X ships its own face landmarks (the 51 inner points of the common 68-point
face layout, as triangle + barycentric coordinates in the model file). Sapiens 2
names its keypoints, so the two are matched by name: eye corners and lid
centres, brow ends, nose root/tip/base/wings, mouth corners and lip centres.
Points without a clear counterpart (midpoints along a curve, ears) are left out.

This depends only on the two models, not on the person or the video.
"""
import numpy as np

# Sapiens index -> 68-point index, or a pair of them (midpoint).
# 68-point layout: 17-21 person's right brow (outer->inner), 22-26 left brow
# (inner->outer), 27-30 nose ridge, 31-35 nose base (right->left), 36-41 right
# eye, 42-47 left eye, 48-59 outer lips, 60-67 inner lips.
SAPIENS_TO_68 = {
    80: 17, 78: 21, 87: 22, 89: 26,                   # brow ends (outer / inner)
    71: 27, 178: 30, 180: 31, 179: 33, 181: 35,       # nose root, tip, wings, base
    121: 36, 120: 39, 96: 42, 97: 45,                 # eye corners (upper lash line ends)
    122: (37, 38), 163: (40, 41),                     # right eye: upper / lower lid centre
    98: (43, 44), 146: (46, 47),                      # left eye: upper / lower lid centre
    188: 48, 189: 54, 190: 51, 191: 57,               # mouth corners, outer lip centres
    204: 60, 205: 64, 206: 62, 207: 66,               # inner mouth corners and centres
}


def face_pairs(model_npz, v_template):
    """[(sapiens_index, smplx_vertex)] from the SMPL-X file's landmark embedding."""
    d = np.load(model_npz, allow_pickle=True)
    if "lmk_faces_idx" not in d.files:
        return []
    f = np.asarray(d["f"])
    L = (v_template[f[d["lmk_faces_idx"]]] * np.asarray(d["lmk_bary_coords"])[..., None]).sum(1)   # (51,3): 17..67
    pt = lambda i: L[i - 17]
    # sanity: the 68-point "right" eye must be the person's right (-X in SMPL-X)
    assert pt(36)[0] < pt(45)[0], "unexpected landmark handedness"
    out = []
    for s, t in SAPIENS_TO_68.items():
        p = pt(t) if isinstance(t, int) else 0.5 * (pt(t[0]) + pt(t[1]))
        out.append((s, int(np.argmin(np.linalg.norm(v_template - p, axis=1)))))
    return out
