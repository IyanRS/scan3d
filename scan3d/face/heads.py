"""Loads a subject's head crops and the solved head, and saves the posed head of every shot."""
from pathlib import Path

import cv2
import numpy as np
import torch

from ..facefit import Fit, Model, Pixels
from .common import MP, WORK, T64


FIRM = 1000.                                         # a lens held to about 3%: the network's landings alone cannot tell it


def free_head(n=None):
    """The head model with all its shape unknowns; n: as many as a saved solve has (older ones lack the fine ones)."""
    M = Model(MP).add_modes(150)
    return M if n == M.S.shape[2] else M.add_face_modes()


class Crops:
    """Head crops with where the network says each vertex lands (uv), and which shots may be used for what."""

    def __init__(self, sub):
        self.sub, self.H = Path(sub), Path(sub).joinpath(*WORK)
        S, P = np.load(self.H / "stills.npz"), np.load(self.H / "preds.npz")
        fr = np.load(self.sub / "head" / "frames.npz", allow_pickle=True)
        row = {Path(str(c)).name: i for i, c in enumerate(fr["crop"])}
        self.names = np.array([str(n) for n in S["frames"]])
        r = np.array([row[n] for n in self.names])
        w, h = fr["w"][r], fr["h"][r]
        side = np.maximum(w, h)
        k = 512 / side
        # the lens looks through the middle of the whole frame, wherever the crop is
        self.pp = np.stack([(fr["size_w"][r] / 2 - fr["x0"][r] + (side - w) // 2) * k,
            (fr["size_h"][r] / 2 - fr["y0"][r] + (side - h) // 2) * k], 1)
        self.uv = P["vc"].astype(float) * 512
        self.usable = S["usable"].astype(bool)
        self.held = ~self.usable & S["seen"].astype(bool)
        z = np.load(self.H / "crop_skin.npz")
        o = {str(n): i for i, n in enumerate(z["names"])}
        self.mask = z["skin"][[o[n] for n in self.names]]

    def pictures(self, s):
        return [cv2.imread(str(self.sub / "head" / "rdf" / "crops512" / self.names[i])) for i in s]

    def fit(self, M, s, lens=8., hold=1., **k):
        """lens: first guess, degrees across the crop. hold: how firmly every shot keeps to it."""
        return Fit(M, self.uv[s], np.full(self.uv[s].shape[:2], 1.5), self.pp[s], 256 / np.tan(np.radians(lens) / 2),
            W_focal=hold, **k)

    def solved(self, name):
        """The saved solve, exactly as it ended, and which shots it used."""
        z = np.load(self.H / f"{name}.npz")
        M = free_head(len(z["b"]))
        pos = {n: i for i, n in enumerate(self.names)}
        s = np.array([pos[str(n)] for n in z["names"]])
        assert not self.held[s].any(), "the solve used shots that are kept for judging"
        F = self.fit(M, s)
        F.b, F.e, F.jaw, F.R, F.t = (T64(z[k]) for k in ("b", "e", "jaw", "R", "t"))
        F.lf = T64(np.log(256 / np.tan(np.radians(z["fov"]) / 2))).reshape(F.lf.shape)
        off = np.abs(F.neutral() - z["neutral"]).max() * 1e3
        assert off < .01, f"the head could not be rebuilt: {off:.3f} mm off"
        return F, s

    def posed_only(self, name, M):
        """The finished shape posed in the shots it never saw: only pose, lens and expression move."""
        X = np.load(self.H / f"{name}.npz")["neutral"].astype(float)
        s = np.flatnonzero(self.held)
        lens = float(np.median(np.load(self.H / f"{name}.npz")["fov"]))
        F = self.fit(M, s, lens, FIRM, D=X - M.v.cpu().numpy(), W_shape=1e13).run(40)
        F.W["focal"] = 1.
        Pixels(M, self.pictures(s), masks=self.mask[s]).refine(F, F.uv.clone(), 3, log=lambda x: None)
        return F, s


def save_states(sub, name):
    """eyestate_fit.npz and eyestate_held.npz. Starts lids and lips afresh: run those again afterwards."""
    c = Crops(sub)
    n = lambda x: x.detach().cpu().numpy()
    for tag in ("held", "fit"):
        F, s = c.posed_only(name, Model(MP)) if tag == "held" else c.solved(name)
        P = F.project(slice(0, F.N), F.m.neutral(F.b, F.D))[0]
        np.savez(c.H / f"eyestate_{tag}.npz", P=n(P).astype(np.float32), R=n(F.R), t=n(F.t), f=np.exp(n(F.lf)).ravel(),
            pp=c.pp[s], names=c.names[s], X=n(F.m.neutral(F.b, F.D)), e=n(F.e), jaw=n(F.jaw), uv=c.uv[s],
            J=n(F.m.J + F.m.Jd @ F.b))
        print(f"{tag}: {len(s)} shots")
        torch.cuda.empty_cache()
