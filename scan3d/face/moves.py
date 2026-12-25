"""The expression of every shot, as GNM's own fit finds it (gnm_fit.py), on the head solved from the videos. GNM knows lids, lips, cheeks
and brows as they really go, and 729 points of a face; the head's shape stays ours. The fit may correct that shape a little, the same in all
shots, or it would bend cheeks and jaw in each to reach its points; the correction is then dropped and every head put back to where the
picture has it.

What is measured on the head model's points (lids, jaw, brows) is read off GNM's mesh, so later stages go on from there."""
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import brows, fine, gnm
from .common import BALL, CURVE, V0, WORK, State, lids_of
from .gaze import axis
from .lids import rig_of

BATCH = 24                                           # shots fitted together: more need more memory (about 9 GB for 36)
ENV = "SCAN3D_GNM_PYTHON"                            # the Python that GNM is installed in, if not models/gnm/env
FRONT = .03                                          # m: points of the average head this far forward are face


def python():
    """GNM's own Python."""
    at = Path(os.environ.get(ENV, gnm.OUT.parent / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")))
    if not at.exists():
        raise FileNotFoundError(f"GNM's own Python is not at {at}: see 'Face' in the README, or set {ENV}")
    return at


def forget(sub):
    """Shots are again as the solve has them."""
    for tag in ("fit", "held"):
        Path(sub).joinpath(*WORK, f"moves_{tag}.npz").unlink(missing_ok=True)


def fit(s, folder):
    """Runs GNM's fit on the shots of state s, a batch at a time, spread over the footage. What it found, by shot."""
    folder.mkdir(exist_ok=True)
    Y, J, (R, t) = gnm.wear(s.X)
    n = -(-s.N // BATCH)
    face, got = V0[:BALL["L"][0], 2] > FRONT, {}
    for b in range(n):
        i, job, out = np.arange(b, s.N, n), folder / f"{s.tag}_{b}_job.npz", folder / f"{s.tag}_{b}.npz"
        K = np.zeros((len(i), 3, 3))
        K[:, 0, 0] = K[:, 1, 1] = s.f[i]
        K[:, :2, 2], K[:, 2, 2] = s.pp[i], 1
        q = s.q[i][:, :len(face)][:, face]
        np.savez(job, names=s.names[i], K=K, box=np.concatenate([q.min(1), q.max(1)], 1), rest=Y @ R.T + t, joints=J @ R.T + t,
            folder=str(s.sub / "head" / "rdf" / "crops512"), cache=str(gnm.CACHE))
        # -P: beside that script lies a gnm.py that is not the package
        subprocess.run([str(python()), "-P", str(Path(__file__).with_name("gnm_fit.py")), str(job), str(out)], check=True)
        got.update(found(np.load(out)))
        job.unlink()
    return got


def found(z):
    """By shot name, what GNM's fit saved: expression, joints' turns, shift, where the lens is, and the face with the shape corrected."""
    return {str(n): {k: z[k][i].astype(float) for k in ("expression", "rotations", "translation", "ext", "posed")}
        for i, n in enumerate(z["name"])}


def seat(P, Q, f, n, rounds=25):
    """The turn and shift that bring face points P (m,3) to where Q, with normals n, lands in the picture (camera space, focal length f):
    x -> R x + t. The shape stays."""
    c, R, t = P.mean(0), np.eye(3), Q.mean(0) - P.mean(0)
    flat = lambda X: X[:, :2] / X[:, 2:]
    see = np.clip(-(n * Q).sum(1) / np.linalg.norm(Q, axis=1), 0, 1)
    for _ in range(rounds):
        X = (P - c) @ R.T
        Y = X + c + t
        z, o, r = Y[:, 2], np.zeros(len(Y)), (flat(Q) - flat(Y)) * f
        A = np.stack([np.stack([f / z, o, -f * Y[:, 0] / z ** 2], 1), np.stack([o, f / z, -f * Y[:, 1] / z ** 2], 1)], 1)
        cross = np.stack([np.stack([o, -X[:, 2], X[:, 1]], 1), np.stack([X[:, 2], o, -X[:, 0]], 1),
            np.stack([-X[:, 1], X[:, 0], o], 1)], 1)
        e = np.linalg.norm(r, axis=1)
        w = np.sqrt(see / (1 + (e / (np.median(e) * 2 + 1e-9)) ** 2))
        x = np.linalg.lstsq((np.concatenate([-A @ cross, A], 2) * w[:, None, None]).reshape(-1, 6), (r * w[:, None]).ravel(), rcond=None)[0]
        R, t = Rotation.from_rotvec(x[:3]).as_matrix() @ R, t + x[3:]
    return R, c + t - R @ c


def head_of(g, worn, f, face, teeth):
    """One shot from what GNM found (g): drawn points in head space (n,3), turn and shift of the head to the camera, and the lower
    teeth's turn and shift in head space. worn: from gnm.wear; f focal length; face: GNM's points to seat it by."""
    Y, J, (Ra, ta) = worn
    ids = fine.laid()["ids"]
    W, (Rm, tm) = gnm.pose(g["expression"], g["rotations"], g["translation"], Y @ Ra.T + ta, J @ Ra.T + ta)
    Re, te = g["ext"][:3, :3], g["ext"][:3, 3]
    C, D = W @ Re.T + te, g["posed"] @ Re.T + te
    n = gnm.normals(D, gnm.model()["triangles"])
    Rs, ts = seat(C[face], D[face], f, n[face])
    R = Rs @ Re @ Rm @ Ra                            # head space, GNM's upright one, its posed one, camera, seated
    t = Rs @ (Re @ (Rm @ ta + tm) + te) + ts
    V = (C @ Rs.T + ts - t) @ R
    eyes = [V[gnm.model()["group"][k]].mean(0) - Y[gnm.model()["group"][k]].mean(0) for k in ("left_eye", "right_eye")]
    _, Rj, tj = gnm.sim(Y[teeth], V[teeth], scale=False)
    return V[ids], eyes, R, t, Rj, tj


def brows_of(X, V):
    """Brow settings (see brows.moved) that come closest to how the drawn points V (n,3) lie against the resting head X."""
    Y = fine.rest(X)
    q, d = (Y - brows.between_eyes(X)) * 1e3, (V - Y) * 1e3
    out = {}
    for e, side in (("L", 1), ("R", -1)):
        k = np.flatnonzero((q[:, 2] > -40) & (q[:, 0] * side > 4) & (q[:, 0] * side < 58) & (q[:, 1] > 9) & (q[:, 1] < 30))
        each = [[c * np.ones(len(k)) for c in v] for v in np.eye(6)]
        A = np.stack([np.concatenate(brows.moved(v, side, q[k, 0], q[k, 1])) for v in each], 1)
        out[e] = np.linalg.solve(A.T @ A + len(k) * np.diag(.05 / brows.USUAL ** 2), A.T @ np.r_[d[k, 0], d[k, 1]])
    return out


def lids_from(rig, P):
    """Lid settings (N,2,4) of each eye that come closest to where heads P (N,V,3) have the edges."""
    out = {}
    for e, g in rig.e.items():
        k = (P - P[:, slice(*BALL[e])].mean(1)[:, None]) @ g["B"].T
        c = np.zeros((len(P), 2, 4))
        for part, ids in enumerate(CURVE[e]):
            for i, q in enumerate(k[:, list(ids)]):
                A = rig.basis(e, part, q[:, 0])
                h = np.arctan2(q[:, 1], q[:, 2]) - rig.line(e, "UL"[part], q[:, 0])
                c[i, part] = np.linalg.solve(A.T @ A + 1e-4 * np.eye(4), A.T @ h)
        out[e] = c
    return out


def carry(s, got):
    """moves_<tag>.npz for state s (the shots as they are so far), from what GNM found. Lids, brows and gaze follow."""
    worn, m = gnm.wear(s.X), gnm.model()
    ids = np.arange(len(m["template_vertex_positions"]))
    T = m["template_vertex_positions"]
    face = np.flatnonzero(m["group"]["skin_exterior"] & (T[:, 2] > .045) & (T[:, 1] > .185) & (T[:, 1] < .36) & (ids % 2 == 0))
    teeth = np.flatnonzero(m["group"]["lower_teeth_and_gums"] & m["group"]["teeth"])
    before = State(s.sub, s.tag).R                   # what gaze is told against so far
    J = np.load(s.H / f"eyestate_{s.tag}.npz")["J"]
    n = len(fine.laid()["ids"])
    out = {k: [] for k in ("V", "P", "R", "t", "jaw", "slide", "browL", "browR")}
    for i, name in enumerate(s.names):
        V_, eyes, R, t, Rj, tj = head_of(got[name], worn, s.f[i], face, teeth)
        V = fine.rest(s.X)
        V[:n] = V_
        for e, d in zip("LR", eyes):
            V[n:][fine.on_ball(e)] += d
        a = brows_of(s.X, V)
        for k, v in dict(V=V, P=fine.back(V, s.X), R=R, t=t, jaw=Rotation.from_matrix(Rj).as_rotvec(), slide=tj + Rj @ J - J,
                browL=a["L"], browR=a["R"]).items():
            out[k].append(v)
    out = {k: np.array(v) for k, v in out.items()}
    rig = rig_of(s, gnm=True)
    c = lids_from(rig, out["P"])
    np.savez(s.H / f"moves_{s.tag}.npz", names=s.names, V=out.pop("V").astype(np.float32), lidsL=c["L"], lidsR=c["R"], **out)
    np.savez(brows.file(s), names=s.names, L=out["browL"], R=out["browR"])
    f = s.H / f"eyelids_{s.tag}.npz"
    z = dict(np.load(f))
    [z.pop(k, None) for k in ("L2", "R2")]
    np.savez(f, **dict(z, **c))
    f = s.H / f"eyegaze_{s.tag}.npz"
    if f.exists():                                   # eyes keep looking where they did in the picture
        z = dict(np.load(f))
        for k in ("gaze", "gaze2"):
            if k in z:
                a = np.einsum("nba,nbc,nc->na", out["R"], before, axis(*z[k].T))
                z[k] = np.stack([np.arctan2(a[:, 0], a[:, 2]), np.arcsin(a[:, 1].clip(-1, 1))], 1)
        np.savez(f, **z)
    return out


def find(sub, tags=("fit", "held")):
    """The stage: moves_fit.npz and moves_held.npz."""
    for tag in tags:
        s = State(sub, tag, brows=False, moves=False)
        out = carry(s, fit(s, s.H / "gnm"))
        now = State(sub, tag)
        rig, c = rig_of(now), lids_of(now)
        g = [np.median(np.subtract(*rig.lines(e, c[e], np.zeros(1)))) * 13.3 for e in "LR"]
        print(f"{tag}: {s.N} shots; jaw open {np.degrees(np.median(np.linalg.norm(out['jaw'], axis=1))):.0f} degrees typically, "
            f"eyes {np.mean(g):.1f} mm", flush=True)
