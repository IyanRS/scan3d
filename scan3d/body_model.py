"""Minimal SMPL-X body model (linear blend skinning) in PyTorch.

Only what this project needs: shape (betas), body pose, hands, jaw and eyes
(`extra`) and facial expression (`expr`, the first NUM_EXPR SMPL-X expression
components). Reads the official SMPLX_*.npz files directly,
so the `smplx` pip package is not required.

Coordinates: SMPL-X convention, metres, Y up, the body faces +Z, the person's
left side is +X.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "jaw", "left_eye", "right_eye",
    "left_index1", "left_index2", "left_index3", "left_middle1", "left_middle2",
    "left_middle3", "left_pinky1", "left_pinky2", "left_pinky3", "left_ring1",
    "left_ring2", "left_ring3", "left_thumb1", "left_thumb2", "left_thumb3",
    "right_index1", "right_index2", "right_index3", "right_middle1",
    "right_middle2", "right_middle3", "right_pinky1", "right_pinky2",
    "right_pinky3", "right_ring1", "right_ring2", "right_ring3", "right_thumb1",
    "right_thumb2", "right_thumb3",
]
J = {n: i for i, n in enumerate(JOINT_NAMES)}
NUM_BODY_JOINTS = 21  # joints 1..21 are posed; 22..54 stay at rest


def axis_angle_to_matrix(aa: torch.Tensor) -> torch.Tensor:
    """(..., 3) axis-angle -> (..., 3, 3) rotation matrices (Rodrigues)."""
    angle = torch.linalg.norm(aa + 1e-12, dim=-1, keepdim=True)
    axis = aa / angle
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*aa.shape[:-1], 3, 3)
    s = torch.sin(angle)[..., None]
    c = torch.cos(angle)[..., None]
    eye = torch.eye(3, dtype=aa.dtype, device=aa.device).expand_as(K)
    return eye + s * K + (1 - c) * (K @ K)


@dataclass
class BodyOutput:
    vertices: torch.Tensor  # (B, V, 3)
    joints: torch.Tensor    # (B, 55, 3)
    landmarks: torch.Tensor  # (B, L, 3) named surface points, see LANDMARKS
    Tv: torch.Tensor | None = None       # (B, V, 4, 4) per-vertex skinning transform (with lbs=True)
    v_unposed: torch.Tensor | None = None  # (B, V, 3) rest-space vertices with shape, expression and
                                           # pose correctives, before skinning (with lbs=True)


NUM_EXPR = 50          # SMPL-X ships 100; the first 50 carry nearly all the variation


class SMPLXLite(torch.nn.Module):
    LANDMARKS = ["nose", "left_ear", "right_ear", "left_heel", "right_heel",
                 "left_toe", "right_toe", "head_top"]

    def __init__(self, npz_path, num_betas: int = 16, device="cpu"):
        super().__init__()
        d = np.load(npz_path, allow_pickle=True)
        f32 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))
        v_template = f32(d["v_template"])
        V = v_template.shape[0]
        shapedirs = f32(d["shapedirs"])[:, :, :num_betas]           # (V,3,nb)
        posedirs = f32(d["posedirs"])                                 # (V,3,486) or (486,3V)
        if posedirs.ndim == 3:
            posedirs = posedirs.reshape(V * 3, -1).T                  # (486, 3V)
        self.num_betas = shapedirs.shape[-1]
        self.register_buffer("v_template", v_template)
        self.register_buffer("shapedirs", shapedirs)
        self.register_buffer("posedirs", posedirs)
        full = np.asarray(d["shapedirs"])
        nexp = min(NUM_EXPR, max(full.shape[-1] - 300, 0))
        self.num_expr = nexp
        self.register_buffer("exprdirs", f32(full[:, :, 300:300 + nexp]))   # (V,3,ne)
        self.register_buffer("J_regressor", f32(d["J_regressor"]))      # (55,V)
        self.register_buffer("weights", f32(d["weights"]))              # (V,55)
        self.faces = np.asarray(d["f"], dtype=np.int64)
        kt = np.asarray(d["kintree_table"], dtype=np.int64)
        parents = kt[0].copy()
        parents[0] = -1
        self.parents = parents
        self.num_joints = len(parents)
        self._find_landmarks()
        self.to(device)

    # ------------------------------------------------------------------ setup
    def _find_landmarks(self):
        """Pick landmark vertices geometrically from the template, so we don't
        depend on hard-coded vertex ids."""
        v = self.v_template.numpy()
        w = self.weights.numpy()
        jt = (self.J_regressor.numpy() @ v)
        head_w = w[:, J["head"]] + w[:, J["jaw"]] + w[:, J["left_eye"]] + w[:, J["right_eye"]]
        head = np.where(head_w > 0.5)[0]
        eye_y = 0.5 * (jt[J["left_eye"], 1] + jt[J["right_eye"], 1])
        nose = head[np.argmax(v[head, 2])]
        band = head[np.abs(v[head, 1] - (eye_y - 0.03)) < 0.025]
        left_ear = band[np.argmax(v[band, 0])]
        right_ear = band[np.argmin(v[band, 0])]
        head_top = head[np.argmax(v[head, 1])]

        def foot(side):
            fw = w[:, J[f"{side}_ankle"]] + w[:, J[f"{side}_foot"]]
            ids = np.where(fw > 0.5)[0]
            low = ids[v[ids, 1] < v[ids, 1].min() + 0.02]
            return low[np.argmin(v[low, 2])], low[np.argmax(v[low, 2])]

        lh, lt = foot("left")
        rh, rt = foot("right")
        self.landmark_ids = np.array([nose, left_ear, right_ear, lh, rh, lt, rt, head_top])

    # ---------------------------------------------------------------- forward
    def shaped(self, betas: torch.Tensor):
        """Rest-pose vertices and joints for the given betas. betas: (B, nb)."""
        v = self.v_template + torch.einsum("bk,vck->bvc", betas, self.shapedirs)
        j = torch.einsum("jv,bvc->bjc", self.J_regressor, v)
        return v, j

    def forward(self, betas, global_orient, body_pose, transl=None, extra=None,
                offsets=None, expr=None, lbs=False) -> BodyOutput:
        """betas (B,nb); global_orient (B,3); body_pose (B,21,3); transl (B,3);
        extra (B,33,3): jaw, left eye, right eye, left hand (15), right hand (15),
        flat-hand convention (zeros = open flat hands); offsets (V,3) or (B,V,3):
        personal detail added to the rest mesh after the skeleton is placed;
        expr (B,ne): facial expression (moves face vertices, not the skeleton);
        lbs: also return the skinning transforms (translation included) and the
        unposed vertices, so points near the body can be carried along with it."""
        B = global_orient.shape[0]
        if betas.shape[0] == 1 and B > 1:
            betas = betas.expand(B, -1)
        v_shaped, j_rest = self.shaped(betas)
        if offsets is not None:
            v_shaped = v_shaped + offsets
        if expr is not None and self.num_expr:
            e = expr[:, :self.num_expr].to(v_shaped.dtype)
            if e.shape[0] == 1 and B > 1:
                e = e.expand(B, -1)
            v_shaped = v_shaped + torch.einsum("bk,vck->bvc", e, self.exprdirs)
        if extra is None:
            rest = torch.zeros(B, self.num_joints - 1 - NUM_BODY_JOINTS, 3,
                               dtype=body_pose.dtype, device=body_pose.device)
        else:
            rest = extra.reshape(B, -1, 3).to(body_pose.dtype)
        full = torch.cat([global_orient[:, None], body_pose, rest], 1)   # (B,55,3)
        R = axis_angle_to_matrix(full)                                     # (B,55,3,3)
        eye = torch.eye(3, device=R.device, dtype=R.dtype)
        pose_feat = (R[:, 1:] - eye).reshape(B, -1)
        v_posed = v_shaped + (pose_feat @ self.posedirs).reshape(B, -1, 3)

        # forward kinematics
        parents = self.parents
        rel = j_rest.clone()
        rel[:, 1:] = j_rest[:, 1:] - j_rest[:, parents[1:]]
        T = torch.zeros(B, self.num_joints, 4, 4, dtype=R.dtype, device=R.device)
        T[..., :3, :3] = R
        T[..., :3, 3] = rel
        T[..., 3, 3] = 1
        chain = [T[:, 0]]
        for i in range(1, self.num_joints):
            chain.append(chain[parents[i]] @ T[:, i])
        G = torch.stack(chain, 1)                                         # (B,55,4,4)
        joints = G[..., :3, 3]
        # remove rest joint location so G maps rest-space vertices
        corr = torch.einsum("bjik,bjk->bji", G[..., :3, :3], j_rest)
        G = G.clone()
        G[..., :3, 3] = G[..., :3, 3] - corr
        Tv = torch.einsum("vj,bjik->bvik", self.weights, G)               # (B,V,4,4)
        verts = torch.einsum("bvik,bvk->bvi", Tv[..., :3, :3], v_posed) + Tv[..., :3, 3]
        if transl is not None:
            verts = verts + transl[:, None]
            joints = joints + transl[:, None]
        if lbs:
            if transl is not None:
                Tv = Tv.clone()
                Tv[..., :3, 3] = Tv[..., :3, 3] + transl[:, None]
            return BodyOutput(verts, joints, verts[:, self.landmark_ids], Tv, v_posed)
        return BodyOutput(verts, joints, verts[:, self.landmark_ids])

    def convert_betas(self, betas, source: "SMPLXLite"):
        """Shape parameters of this model whose rest mesh best matches `source`'s
        rest mesh for `betas` (least squares on centred vertices)."""
        b = torch.as_tensor(betas, dtype=source.v_template.dtype, device=source.v_template.device)
        y, _ = source.shaped(b[None])
        y = (y[0] - y[0].mean(0)).cpu().double()
        T = (self.v_template - self.v_template.mean(0)).cpu().double()
        S = self.shapedirs.cpu().double()
        S = S - S.mean(0, keepdim=True)
        A = S.reshape(-1, S.shape[-1])
        sol = torch.linalg.lstsq(A, (y - T).reshape(-1, 1)).solution[:, 0]
        return sol.float().numpy()

    def height(self, betas: torch.Tensor) -> torch.Tensor:
        """Standing height (m) of the rest pose: head top to lowest foot point."""
        v, _ = self.shaped(betas)
        return v[..., 1].max(-1).values - v[..., 1].min(-1).values
