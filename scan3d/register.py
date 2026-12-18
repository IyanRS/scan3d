"""Per-frame pose registration against Sapiens 2 measurements.

The body fit places each frame's pose from sparse keypoints and outlines; body
parts are typically 20-30 degrees off. Surface detail can only be fused across
frames once every frame lines up, so each frame's pose (global rotation,
translation, 21 body joints, jaw) is refined against three dense signals:

* keypoints - 28 Sapiens keypoints (body, wrists, and the face: eyes, eye
              corners, nose tip, chin, ears) against SMPL-X joints / vertices
* parts     - every visible point of an SMPL-X part (upper arm, shin, head ...)
              must land on pixels Sapiens labels as that part (or clothing
              that can cover it): distance transforms per part
* normals   - visible surface normals must match the measured ones (skin
              fully, clothing half, hair not at all); this fixes rotations
              that keypoints barely see (head turn and tilt, forearm twist)
* hands     - finger keypoints from hand close-ups (hands.py) set the finger joints
              and wrists, at a scale relative to the hand's size in the picture
* outline   - every skin pixel of the person must be covered by the matching
              body part ("cover"), and the body must stay inside the person,
              clothes included ("inside"). Both keep pulling at any distance,
              so a raised arm gets lifted even when it starts far off.

with a prior keeping the pose near the fit. Shape stays fixed.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .body_model import J, SMPLXLite
from .paths import smplx_path
from .sapiens import CLASSES, CLOTH_IDS, HAIR_IDS, KP, NON_BODY_IDS, load_sapiens

C = {n: i for i, n in enumerate(CLASSES)}
FACE_CLS = ["Face_Neck", "Hair", "Eyeglass", "Lower_Lip", "Upper_Lip", "Lower_Teeth", "Upper_Teeth", "Tongue"]
TOP = ["Upper_Clothing", "Apparel"]
BOTTOM = ["Lower_Clothing", "Apparel"]
# SMPL-X part -> (joints whose skinning dominates it, Sapiens classes it may show as)
PARTS = {
    "head": ([15, 22, 23, 24], FACE_CLS),
    "torso": ([0, 3, 6, 9, 12, 13, 14], ["Torso", "Face_Neck"] + TOP + BOTTOM),
    "l_uarm": ([16], ["Left_Upper_Arm"] + TOP), "r_uarm": ([17], ["Right_Upper_Arm"] + TOP),
    "l_farm": ([18], ["Left_Lower_Arm"] + TOP), "r_farm": ([19], ["Right_Lower_Arm"] + TOP),
    "l_hand": ([20] + list(range(25, 40)), ["Left_Hand"]), "r_hand": ([21] + list(range(40, 55)), ["Right_Hand"]),
    "l_thigh": ([1], ["Left_Upper_Leg"] + BOTTOM), "r_thigh": ([2], ["Right_Upper_Leg"] + BOTTOM),
    "l_shin": ([4], ["Left_Lower_Leg", "Left_Sock"] + BOTTOM), "r_shin": ([5], ["Right_Lower_Leg", "Right_Sock"] + BOTTOM),
    "l_foot": ([7, 10], ["Left_Foot", "Left_Shoe", "Left_Sock", "Lower_Clothing"]),
    "r_foot": ([8, 11], ["Right_Foot", "Right_Shoe", "Right_Sock", "Lower_Clothing"]),
}
DT_DOWN = 2            # part distance maps at half the stored-map resolution
KP_SIGMA = 8.0         # px (stored map, person ~460 px tall)
PART_SIGMA = 12.0
ROT_SIGMA = 0.25       # rad per joint, prior on the change from the fit
TRANSL_SIGMA = 0.15
JAW_PRIOR = 0.05          # singers open their mouths: the jaw may move freely
INSIDE_W = 5.0           # the body must not swell past the person to cover skin
N_SKIN = 600              # skin pixels sampled per frame for the cover term
OUT_SCALE = 3.0           # px, robust scale of the outline terms
MIN_SKIN_COV, MAX_MISSED, MIN_INSIDE = 0.5, 3.0, 0.5   # frame rejection after registration
FACE_W = 0.5          # weight of each face landmark (there are ~25)
FACE_SIGMA = 0.03     # face landmark scale, as a fraction of the face's height in the picture
FACE_TERM_W = 1.0
FACE_BODY_GRAD = 0.25  # share of the face term's pull that reaches the body and its placement
HEAD_POSE = [J["neck"] - 1, J["head"] - 1]   # body_pose rows the face term may turn
EXPR_W = 0.005        # pull of the expression toward neutral (units: SMPL-X expression std)
VSTRIDE = 2               # every 2nd vertex projected for the outline terms
HAND_SIGMA = 0.08     # hand keypoint scale, as a fraction of the hand's length in the picture
HAND_TERM_W = 1.0
HAND_ROT_SIGMA = 0.6  # rad per finger joint, prior on the change from the start
WRIST_POSE = [J["left_wrist"] - 1, J["right_wrist"] - 1]
# body_pose rows the hand term may turn fully: the arm chains (none of them moves the head or face)
ARM_POSE = [J[f"{s}_{j}"] - 1 for s in ("left", "right") for j in ("collar", "shoulder", "elbow", "wrist")]


def kp_targets(model: SMPLXLite):
    """[(sapiens kp index, 'joint'|'vertex', id, weight)] on the SMPL-X body."""
    v = model.v_template.detach().cpu().numpy()
    W = model.weights.detach().cpu().numpy()
    lm = dict(zip(model.LANDMARKS, model.landmark_ids))
    out = []
    for side, s in (("left", "l"), ("right", "r")):
        for name, j, w in (("shoulder", f"{side}_shoulder", 0.5), ("elbow", f"{side}_elbow", 1.0),
                           ("wrist", f"{side}_wrist", 1.0), ("hip", f"{side}_hip", 0.4),
                           ("knee", f"{side}_knee", 1.0), ("ankle", f"{side}_ankle", 1.0)):
            out.append((KP[f"{side}_{name}"], "joint", J[j], w))
        out.append((KP[f"{side}_ear"], "vertex", int(lm[f"{side}_ear"]), 0.7))
        out.append((KP[f"{side}_heel"], "vertex", int(lm[f"{side}_heel"]), 0.7))
        out.append((KP[f"{side}_big_toe"], "vertex", int(lm[f"{side}_toe"]), 0.7))
        # eyes: the pupil = front-most eyeball vertex; corners = ends of the lid ring
        ej = 23 if side == "left" else 24
        eyeball = np.nonzero(W[:, ej] > 0.5)[0]
        out.append((KP[f"{side}_eye"], "vertex", int(eyeball[np.argmax(v[eyeball, 2])]), 1.0))
        c = v[eyeball].mean(0)
        lid = np.nonzero((W[:, ej] < 0.1) & (np.linalg.norm(v - c, axis=1) < 0.022) & (v[:, 2] > c[2]))[0]
        lid = lid[np.abs(v[lid, 1] - c[1]) < 0.004]
        out.append((KP[f"{s}_inner_eye"], "vertex", int(lid[np.argmin(np.abs(v[lid, 0]))]), 1.0))
        out.append((KP[f"{s}_outer_eye"], "vertex", int(lid[np.argmax(np.abs(v[lid, 0]))]), 0.7))
    out.append((KP["tip_of_nose"], "vertex", int(lm["nose"]), 1.0))
    out.append((KP["neck"], "joint", J["neck"], 0.3))
    head = W[:, [J["head"], 22]].sum(1) > 0.5
    mid = np.nonzero(head & (np.abs(v[:, 0]) < 0.004) & (v[:, 2] > v[lm["nose"], 2] - 0.06))[0]
    out.append((KP["tip_of_chin"], "vertex", int(mid[np.argmin(v[mid, 1])]), 0.7))
    # mouth opening: inner edges of the lips on the midline (fixed SMPL-X topology)
    out.append((KP["center_of_upper_inner_lip"], "vertex", 8977, 1.0))
    out.append((KP["center_of_lower_inner_lip"], "vertex", 8953, 1.0))
    # face: brows, eyelids, nose, lips (SMPL-X face landmarks matched by name) drive the expression
    from .face_corr import face_pairs
    from .paths import smplx_path
    have = {o[0] for o in out}
    gender = getattr(model, "gender", "neutral")
    for s_idx, vid in face_pairs(smplx_path(gender), v):
        if s_idx not in have:
            out.append((s_idx, "vertex", vid, FACE_W))
    return out


def part_of_face(model, faces):
    W = model.weights
    jpart = torch.full((W.shape[1],), -1, dtype=torch.long, device=W.device)
    for i, (js, _) in enumerate(PARTS.values()):
        jpart[js] = i
    return jpart[W[faces].mean(1).argmax(1)]


def skin_parts():
    """Sapiens skin class -> SMPL-X parts allowed to cover it (bool (29, P))."""
    from .outline import SKIN_IDS
    allow = np.zeros((len(CLASSES), len(PARTS)), bool)
    for pi, (js, cls) in enumerate(PARTS.values()):
        for c in cls:
            if C[c] in SKIN_IDS:
                allow[C[c], pi] = True
    allow[[C["Lower_Lip"], C["Upper_Lip"], C["Lower_Teeth"], C["Upper_Teeth"], C["Tongue"]], 0] = True
    return allow


def outline_maps(sap_item, size, rng, held=None):
    """Skin samples (N_SKIN,2) px + class + valid flag, and the 'outside the person' distance map."""
    from .outline import SKIN_IDS, edge, in_frame, target_person
    A, _, seg, kp = sap_item
    P = target_person(seg, kp)
    S = P & np.isin(seg, SKIN_IDS)
    S = S & cv2.erode(S.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) | (S & edge(P))
    ed = np.argwhere(S & cv2.dilate((~P).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool))
    inner = np.argwhere(S)
    pts = np.zeros((N_SKIN, 2), np.float32); cls = np.zeros(N_SKIN, np.int64); ok = np.zeros(N_SKIN, np.float32)
    pick = []
    if len(ed):                                   # half the samples on the skin's outline
        pick.append(ed[rng.choice(len(ed), min(N_SKIN // 2, len(ed)), replace=False)])
    if len(inner):
        n = N_SKIN - sum(len(x) for x in pick)
        pick.append(inner[rng.choice(len(inner), min(n, len(inner)), replace=False)])
    if pick:
        yx = np.concatenate(pick)
        pts[:len(yx)] = yx[:, ::-1]; cls[:len(yx)] = seg[yx[:, 0], yx[:, 1]]; ok[:len(yx)] = 1
    # outside the person (but inside the picture) -> distance to the person
    from .scene import limit_held
    Pk = P if held is None else P | limit_held(held, P, kp)   # held objects may hide the body: not "outside"
    out = cv2.distanceTransform((~Pk).astype(np.uint8), cv2.DIST_L2, 5)
    out[~in_frame(A, seg.shape, size)] = 0          # parts outside the picture can't be checked
    return pts, cls, ok, out.astype(np.float32)


def frame_maps(sap_item, dev, cloth_w=0.5):
    """Per-frame tensors: normals (3,h,w), normal weight (h,w), part distance maps (P,h',w'), part present (P,)."""
    A, nmap, seg, kp = sap_item
    fg = cv2.erode((seg > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    wcls = np.where(np.isin(seg, CLOTH_IDS), cloth_w, 1.0)
    wcls[np.isin(seg, HAIR_IDS + NON_BODY_IDS)] = 0
    nw = (fg * wcls).astype(np.float32)
    small = seg[::DT_DOWN, ::DT_DOWN]
    dts, present = [], []
    for js, cls in PARTS.values():
        m = np.isin(small, [C[c] for c in cls])
        present.append(m.sum() > 20)
        dts.append(np.minimum(cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5), 500) * DT_DOWN)
    return (torch.as_tensor(nmap, device=dev).permute(2, 0, 1), torch.as_tensor(nw, device=dev),
            torch.as_tensor(np.stack(dts), device=dev), torch.as_tensor(present, device=dev),
            torch.as_tensor(A, device=dev), torch.as_tensor(kp, device=dev))


def sample(maps, xy, size):
    """Bilinear sample (B,C,h,w) maps at (B,N,2) pixel coords given in a (H,W) frame of `size`."""
    H, W = size
    g = torch.stack([xy[..., 0] / (W - 1) * 2 - 1, xy[..., 1] / (H - 1) * 2 - 1], -1)[:, :, None]
    return F.grid_sample(maps, g, align_corners=True, padding_mode="border")[..., 0]   # (B,C,N)


class Context:
    """Everything the per-frame losses share: model, part labels, keypoint targets, measurements."""

    def __init__(self, subject: Path, fit, model):
        from .scene import BLEND_MAX, load_scene
        dev = self.dev = model.v_template.device
        self.fit, self.model = fit, model
        self.sap = load_sapiens(subject)
        self.scene = load_scene(subject)
        self.blended = {k for k, (_, b) in self.scene.items() if b > BLEND_MAX}
        self.faces = torch.as_tensor(model.faces, device=dev, dtype=torch.long)
        self.fpart = part_of_face(model, self.faces)
        jpart = torch.full((model.weights.shape[1],), -1, dtype=torch.long, device=dev)
        for i, (js, _) in enumerate(PARTS.values()):
            jpart[js] = i
        self.vsel = torch.arange(0, model.weights.shape[0], VSTRIDE, device=dev)
        self.vpart = jpart[model.weights[self.vsel].argmax(1)]                   # (Nv,)
        self.allow = torch.as_tensor(skin_parts(), device=dev)                  # (29,P)
        kpt = kp_targets(model)
        self.kp_idx = torch.tensor([k[0] for k in kpt], device=dev)
        self.kp_w = torch.tensor([k[3] for k in kpt], device=dev)
        self.kp_face = torch.tensor([k[3] == FACE_W and k[1] == "vertex" for k in kpt], device=dev)
        self.kp_isj = torch.tensor([k[1] == "joint" for k in kpt], device=dev)
        self.kp_id = torch.tensor([k[2] for k in kpt], device=dev)
        self.Mcal = torch.tensor([[1., 0, 0], [0, -1, 0], [0, 0, -1]], device=dev)  # Sapiens -> camera
        from .hands import SIDES, load_hands, smplx_hand_points
        self.hands = load_hands(subject)
        hp = [x for s_ in SIDES for x in smplx_hand_points(model)[s_]]           # 42 = left 21, right 21
        self.h_isj = torch.tensor([k == "joint" for k, _ in hp], device=dev)
        self.h_id = torch.tensor([i for _, i in hp], device=dev)
        self.sizes = {f.stem: np.load(f, allow_pickle=True)["size"] for f in (subject / "obs").glob("*.npz")}
        self.hm, self.wm = next(iter(self.sap.values()))[2].shape

    def keys(self):
        used = self.fit.get("used")
        return [k for i, k in enumerate(self.fit["frames"]) if (used is None or bool(used[i])) and k in self.sap
                and k not in self.blended]


def prepare(ctx: Context, ks, rng, cloth_normal_w=0.5):
    """Measurement tensors and starting pose for a batch of frames."""
    from .outline import frame_focal
    dev, fit, sap = ctx.dev, ctx.fit, ctx.sap
    B = len(ks)
    q = dict(ks=ks, B=B)
    q["go0"] = torch.stack([torch.as_tensor(fit["frames"][k][0], device=dev) for k in ks]).float()
    q["pose0"] = torch.stack([torch.as_tensor(fit["frames"][k][1], device=dev).view(21, 3) for k in ks]).float()
    q["tr0"] = torch.stack([torch.as_tensor(fit["frames"][k][2], device=dev) for k in ks]).float()
    q["ex0"] = torch.stack([torch.as_tensor(fit["extra"][k], device=dev) if k in fit.get("extra", {})
                            else torch.zeros(33, 3, device=dev) for k in ks]).float()
    q["expr0"] = torch.stack([torch.as_tensor(fit.get("expr", {}).get(k, np.zeros(ctx.model.num_expr)), device=dev)
                              for k in ks]).float()
    mp = [frame_maps(sap[k], dev, cloth_normal_w) for k in ks]
    q["nmaps"] = torch.stack([m[0] for m in mp]); q["nw"] = torch.stack([m[1] for m in mp])[:, None]
    q["dts"] = torch.stack([m[2] for m in mp]); q["present"] = torch.stack([m[3] for m in mp])
    q["Am"] = torch.stack([m[4] for m in mp]).float(); kps = q["kps"] = torch.stack([m[5] for m in mp])[:, ctx.kp_idx]
    kconf = torch.where(kps[..., 2] > 0.3, kps[..., 2], torch.zeros_like(kps[..., 2])) * ctx.kp_w
    # the face has its own scale: its landmarks are measured relative to the face size
    fconf = torch.where(ctx.kp_face[None] & (kps[..., 2] > 0.5), kps[..., 2], torch.zeros_like(kps[..., 2]))
    fy = torch.where(fconf > 0, kps[..., 1], torch.full_like(kps[..., 1], float("nan")))
    face_h = (fy.nan_to_num(-1e9).max(1).values - fy.nan_to_num(1e9).min(1).values).clamp(min=0)
    q["fconf"] = fconf * (face_h > 15)[:, None] * ((fconf > 0).sum(1) >= 8)[:, None]
    q["fsig"] = (FACE_SIGMA * face_h).clamp(min=1.0)[:, None]
    q["kconf"] = kconf * ~ctx.kp_face[None]
    # hand close-ups: keypoints in map px, confidence, and a scale from each hand's length
    from .hands import MIN_CONF, MIN_SEEN
    hk = torch.zeros(B, 2, 21, 3, device=dev)
    for i, k in enumerate(ks):
        if k in ctx.hands:
            kp, box = ctx.hands[k]
            for s_ in range(2):
                if box[s_].any():
                    hk[i, s_] = torch.as_tensor(kp[s_], device=dev)
    A2 = q["Am"]                                                          # frame px -> map px
    hxy = torch.einsum("bij,bshj->bshi", A2[:, :, :2], hk[..., :2]) + A2[:, None, None, :, 2]
    hc = torch.where(hk[..., 2] > MIN_CONF, hk[..., 2], torch.zeros_like(hk[..., 2]))
    hc = hc * ((hc > 0).sum(-1, keepdim=True) >= MIN_SEEN)
    q["hkp"], q["hconf"] = hxy.reshape(B, 42, 2), hc.reshape(B, 42)
    q["fsz"] = fsz = torch.tensor([[float(x) for x in ctx.sizes[k.rsplit(":", 1)[0]]] for k in ks], device=dev)
    # keypoints on or past the frame edge: a joint out of view gets placed on the edge
    from .hands import EDGE
    uv = torch.linalg.solve(q["Am"][:, None, :, :2], (kps[..., :2] - q["Am"][:, None, :, 2])[..., None])[..., 0]
    m = EDGE * fsz.max(-1).values[:, None]
    inside = (uv[..., 0] > m) & (uv[..., 0] < fsz[:, None, 0] - m) & (uv[..., 1] > m) & (uv[..., 1] < fsz[:, None, 1] - m)
    q["kconf"] = q["kconf"] * inside
    q["fconf"] = q["fconf"] * inside
    q["f"] = torch.tensor([frame_focal(fit, k, fsz[i].tolist()) for i, k in enumerate(ks)], device=dev)
    om = [outline_maps(sap[k], fsz[i].tolist(), rng, ctx.scene[k][0] if k in ctx.scene else None)
          for i, k in enumerate(ks)]
    q["sk_pts"] = torch.as_tensor(np.stack([o[0] for o in om]), device=dev)       # (B,Ns,2)
    q["sk_ok"] = torch.as_tensor(np.stack([o[2] for o in om]), device=dev)        # (B,Ns)
    q["sk_cls"] = torch.as_tensor(np.stack([o[1] for o in om]), device=dev)       # (B,Ns) Sapiens class
    sk_allow = ctx.allow[q["sk_cls"]]                                            # (B,Ns,P)
    q["sk_mask"] = sk_allow.gather(2, ctx.vpart.clamp(min=0)[None, None].expand(B, N_SKIN, -1)) & (ctx.vpart >= 0)
    q["outside"] = torch.as_tensor(np.stack([o[3] for o in om]), device=dev)[:, None]  # (B,1,h,w)
    return q


def new_params(q):
    """Per-frame variables: changes to rotation, pose, translation, jaw; the expression itself."""
    B, dev = q["B"], q["go0"].device
    return dict(d_go=torch.zeros(B, 3, device=dev, requires_grad=True),
                d_pose=torch.zeros(B, 21, 3, device=dev, requires_grad=True),
                d_tr=torch.zeros(B, 3, device=dev, requires_grad=True),
                d_jaw=torch.zeros(B, 3, device=dev, requires_grad=True),
                d_hand=torch.zeros(B, 30, 3, device=dev, requires_grad=True),
                expr=q["expr0"].clone().requires_grad_(True))


def hand_term(h_isj, h_id, joints, verts, to_map, hkp, hsig, hconf):
    """Robust distance of the 42 hand points (left 21, right 21) to the close-up keypoints, in
    units of each hand's own scale, so small and large hands in the picture count the same."""
    Ph = torch.where(h_isj[None, :, None], joints[:, h_id.clamp(max=joints.shape[1] - 1)], verts[:, h_id])
    xyh, _ = to_map(Ph)
    r2 = ((xyh - hkp) ** 2).sum(-1)
    return (hconf * (torch.sqrt(r2 + hsig ** 2) - hsig) / hsig).sum() / hconf.sum().clamp(min=1)


def hand_prior(d_hand):
    return (d_hand ** 2).sum(-1).sum(-1).mean() / HAND_ROT_SIGMA ** 2


def batch_losses(ctx: Context, q, prm, betas, offsets=None, vis=None):
    model, faces, fpart, hm, wm, dev = ctx.model, ctx.faces, ctx.fpart, ctx.hm, ctx.wm, ctx.dev
    B, Am, f, fsz = q["B"], q["Am"], q["f"], q["fsz"]
    go0, pose0, tr0, ex0 = q["go0"], q["pose0"], q["tr0"], q["ex0"]
    d_go, d_pose, d_tr, d_jaw, expr = prm["d_go"], prm["d_pose"], prm["d_tr"], prm["d_jaw"], prm["expr"]
    d_hand = prm["d_hand"]
    kps = q["kps"]

    def to_map(X):
        z = X[..., 2].clamp(min=0.05)
        u = X[..., 0] / z * f[:, None] + fsz[:, None, 0] / 2
        v = X[..., 1] / z * f[:, None] + fsz[:, None, 1] / 2
        mx = Am[:, None, 0, 0] * u + Am[:, None, 0, 1] * v + Am[:, None, 0, 2]
        my = Am[:, None, 1, 0] * u + Am[:, None, 1, 1] * v + Am[:, None, 1, 2]
        return torch.stack([mx, my], -1), z

    ex = ex0.clone()
    ex[:, 0] = ex0[:, 0] + d_jaw
    ex[:, 3:] = ex0[:, 3:] + d_hand
    out = model(betas, go0 + d_go, pose0 + d_pose, tr0 + d_tr, ex, offsets, expr=expr)
    V = out.vertices
    # keypoints
    P = torch.where(ctx.kp_isj[None, :, None], out.joints[:, ctx.kp_id.clamp(max=54)], V[:, ctx.kp_id])
    xy, _ = to_map(P)
    r2 = ((xy - kps[..., :2]) ** 2).sum(-1)
    # confident keypoints keep pulling at any distance (a raised arm can start far off);
    # doubtful ones are robust to being wrong
    far = (torch.sqrt(r2 + KP_SIGMA ** 2) - KP_SIGMA) / KP_SIGMA
    near = r2 / (r2 + KP_SIGMA ** 2)
    kconf = q["kconf"]
    e_kp = (kconf * torch.where(kps[..., 2] > 0.6, far, near)).sum() / kconf.sum().clamp(min=1)
    # the face term moves expression, jaw, neck and head fully; the rest of the body only weakly
    soft = lambda x: FACE_BODY_GRAD * x + (1 - FACE_BODY_GRAD) * x.detach()
    pf = soft(pose0 + d_pose).clone()
    pf[:, HEAD_POSE] = pose0[:, HEAD_POSE] + d_pose[:, HEAD_POSE]
    pf[:, ARM_POSE] = pose0[:, ARM_POSE] + d_pose[:, ARM_POSE]          # the hand term moves the arms
    of = model(betas, soft(go0 + d_go), pf, soft(tr0 + d_tr), ex, offsets, expr=expr)
    Vf = of.vertices
    xyf, _ = to_map(Vf[:, ctx.kp_id.clamp(max=Vf.shape[1] - 1)])
    r2 = ((xyf - kps[..., :2]) ** 2).sum(-1)
    fsig, fconf = q["fsig"], q["fconf"]
    rf = (torch.sqrt(r2 + fsig ** 2) - fsig) / fsig
    e_face = (fconf * rf).sum() / fconf.sum().clamp(min=1)
    # hands: close-up finger keypoints move the fingers and wrists, the rest of the body weakly
    # each hand's scale in map px, from the model (its length over its distance), not the keypoints
    from .hands import hand_length_px
    s_map = torch.sqrt(torch.det(Am[:, :, :2]).abs())                     # map px per frame px
    hsig = (HAND_SIGMA * s_map[:, None] * hand_length_px(of.joints, f[:, None]).detach()).clamp(min=0.5)
    hsig = hsig[..., None].expand(B, 2, 21).reshape(B, 42)
    e_hand = hand_term(ctx.h_isj, ctx.h_id, of.joints, Vf, to_map, q["hkp"], hsig, q["hconf"])
    # surface samples (triangle centroids)
    a, b, c = V[:, faces[:, 0]], V[:, faces[:, 1]], V[:, faces[:, 2]]
    Pc = (a + b + c) / 3
    n = F.normalize(torch.cross(b - a, c - a, dim=-1), dim=-1)
    xy, z = to_map(Pc)
    if vis is None:
        with torch.no_grad():
            facing = (n * F.normalize(-Pc, dim=-1)).sum(-1)
            ins = (xy[..., 0] >= 0) & (xy[..., 0] < wm - 1) & (xy[..., 1] >= 0) & (xy[..., 1] < hm - 1) & (facing > 0.1)
            zi = xy[..., 1].long().clamp(0, hm - 1) * wm + xy[..., 0].long().clamp(0, wm - 1)
            zi = zi + torch.arange(B, device=dev)[:, None] * hm * wm
            zb = torch.full((B * hm * wm,), 1e9, device=dev)
            zb.scatter_reduce_(0, zi[ins], z[ins], "amin")
            zb = -F.max_pool2d(-zb.view(B, 1, hm, wm), 5, 1, 2).view(-1)
            vis = ins & (z <= zb[zi] + 0.02)
    # parts: distance to pixels of the same part (DT at reduced resolution)
    dts, present = q["dts"], q["present"]
    dt = sample(dts, xy / DT_DOWN, dts.shape[-2:])                      # (B,P,N)
    dsel = dt.gather(1, fpart.clamp(min=0)[None, None].expand(B, 1, -1))[:, 0]
    pw = vis.float() * present.gather(1, fpart.clamp(min=0)[None].expand(B, -1)).float() * (fpart >= 0)
    e_part = (pw * dsel ** 2 / (dsel ** 2 + PART_SIGMA ** 2)).sum() / pw.sum().clamp(min=1)
    # normals
    nm = sample(q["nmaps"], xy, (hm, wm)).permute(0, 2, 1) @ ctx.Mcal.T     # (B,N,3) camera
    w_n = vis.float() * sample(q["nw"], xy, (hm, wm))[:, 0]
    e_n = (w_n * (1 - (F.normalize(nm, dim=-1) * n).sum(-1))).sum() / w_n.sum().clamp(min=1)
    # outline: skin covered by its part; body inside the person
    vxy, _ = to_map(V[:, ctx.vsel])
    d2 = torch.cdist(q["sk_pts"], vxy).pow(2)                           # (B,Ns,Nv)
    d2 = torch.where(q["sk_mask"], d2, torch.full_like(d2, 1e8)).min(-1).values
    ok = q["sk_ok"] * (d2 < 1e7)
    rob = lambda x2: (torch.sqrt(x2 + OUT_SCALE ** 2) - OUT_SCALE) / KP_SIGMA
    e_cov = (ok * rob(d2)).sum() / ok.sum().clamp(min=1)
    dout = sample(q["outside"], vxy, (hm, wm))[:, 0]
    e_in = rob(dout ** 2).mean()
    e_pr = ((d_pose ** 2).sum(-1).mean() + (d_go ** 2).sum(-1).mean() + JAW_PRIOR * (d_jaw ** 2).sum(-1).mean()) / ROT_SIGMA ** 2 \
        + (d_tr ** 2).sum(-1).mean() / TRANSL_SIGMA ** 2 \
        + hand_prior(d_hand)
    e_ex = (expr ** 2).sum(-1).mean()
    return dict(kp=e_kp, face=e_face, hand=e_hand, part=e_part, normal=e_n, cover=e_cov, inside=e_in, prior=e_pr, expr=e_ex), vis


def total_loss(L, inside_w=INSIDE_W):
    return (L["kp"] + FACE_TERM_W * L["face"] + HAND_TERM_W * L["hand"] + L["part"] + 2.0 * L["normal"] + L["cover"]
            + inside_w * L["inside"] + 0.02 * L["prior"] + EXPR_W * L["expr"])


def store(q, prm, frames, extra, expr):
    """Write a batch's refined pose and expression into the fit dicts."""
    with torch.no_grad():
        for i, k in enumerate(q["ks"]):
            frames[k] = ((q["go0"] + prm["d_go"])[i].cpu().numpy(), (q["pose0"] + prm["d_pose"])[i].reshape(-1).cpu().numpy(),
                         (q["tr0"] + prm["d_tr"])[i].cpu().numpy())
            ex = q["ex0"][i].clone(); ex[0] += prm["d_jaw"][i]; ex[3:] += prm["d_hand"][i]
            extra[k] = ex.cpu().numpy()
            expr[k] = prm["expr"][i].detach().cpu().numpy()


def register(subject: Path, fit, model, iters=200, chunk=12, log=print, keys=None):
    """Refine each frame's pose and expression with the body shape held fixed (fit's betas and offsets)."""
    ctx = Context(subject, fit, model)
    dev = ctx.dev
    betas = torch.as_tensor(fit["betas"], device=dev).float()[None]
    offsets = None if fit.get("offsets") is None else torch.as_tensor(fit["offsets"], device=dev).float()
    rng = np.random.default_rng(0)
    keys = ctx.keys() if keys is None else keys
    new_frames, new_extra, stats = dict(fit["frames"]), dict(fit.get("extra", {})), []
    new_expr = dict(fit.get("expr", {}))
    for c0 in range(0, len(keys), chunk):
        q = prepare(ctx, keys[c0:c0 + chunk], rng)
        prm = new_params(q)
        opt = torch.optim.Adam(list(prm.values()), lr=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.002)
        vis = None
        for it in range(iters):
            if it % 20 == 0:
                vis = None
            L, vis = batch_losses(ctx, q, prm, betas, offsets, vis)
            loss = total_loss(L)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if it == 0:
                first = {k: float(v.detach()) for k, v in L.items()}
        last = {k: float(v) for k, v in batch_losses(ctx, q, prm, betas, offsets)[0].items()}
        stats.append((first, last))
        log(f"register frames {c0}-{c0 + q['B'] - 1}: " + "  ".join(
            f"{k} {first[k]:.3f}->{last[k]:.3f}" for k in ("kp", "face", "hand", "part", "normal", "cover", "inside")) + f"  prior {last['prior']:.2f}  expr {last['expr'] ** 0.5:.2f}")
        store(q, prm, new_frames, new_extra, new_expr)
    return new_frames, new_extra, new_expr, stats


def mark_unused(subject: Path, out, sc, log=print):
    """Frames that still don't match are the wrong person, a blend of two shots or a broken
    measurement: leave them out of everything downstream. Saves fit.pt."""
    keys = list(out["frames"])
    used = np.array(out["used"], bool).copy()
    from .scene import BLEND_MAX, load_scene
    blended = [k for k, (_, b) in load_scene(subject).items() if b > BLEND_MAX and k in keys]
    for k in blended:
        used[keys.index(k)] = False
    if blended:
        log(f"{len(blended)} cross-fade frames left out: " + ", ".join(k.rsplit(':', 1)[1] for k in blended))
    bad = [k for k, r in sc.items() if r["skin_cov"] < MIN_SKIN_COV or r["missed"] > MAX_MISSED or r["inside"] < MIN_INSIDE]
    for k in bad:
        used[keys.index(k)] = False
    out["used"] = used
    out["outline"] = sc
    torch.save(out, subject / "fit.pt")
    log(f"{len(bad)} frames still off, left out: " + ", ".join(k.rsplit(':', 1)[1] for k in bad))


def run_register(subject: Path, iters=300, log=print):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fit = torch.load(subject / "fit.pt", weights_only=False)
    if fit.get("registered"):
        log("register: fit.pt is already registered; run `fit` again first to redo it")
        return fit
    model = SMPLXLite(smplx_path(fit["gender"]), num_betas=len(fit["betas"]), device=dev)
    frames, extra, expr, stats = register(subject, fit, model, iters, log=log)
    out = dict(fit)
    out["frames"], out["extra"], out["expr"] = frames, extra, expr
    out["registered"] = True
    import shutil
    shutil.copyfile(subject / "fit.pt", subject / "fit_unregistered.pt")
    torch.save(out, subject / "fit.pt")
    from .outline import evaluate
    mark_unused(subject, out, evaluate(subject, "fit.pt"), log)
    log(f"register: refined poses saved to {subject / 'fit.pt'} (previous: fit_unregistered.pt)")
    return out
