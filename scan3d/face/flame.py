"""models/flame/facefit_flame.npz, the head model every stage reads, from the user's own copy of FLAME 2023 (flame2023.pkl, licence:
non-commercial, never part of this repository) and the texture layout among RealDenseFace's files.

    python -m scan3d.face.flame
"""
import pickle

import numpy as np
import scipy.sparse as sp

from ..paths import MODELS

PKL = MODELS / "flame" / "flame2023.pkl"
ASSETS = MODELS / "realdenseface" / "weights" / "flame" / "flame_assets.npz"
OUT = MODELS / "flame" / "facefit_flame.npz"
BALLS = np.array([[3931, 4477], [4477, 5023]])       # vertices of the left and right eyeball
JAW = 2                                              # joints: root, neck, jaw, eyes


class Plain:
    """Stands in for the array classes of a library that the file was saved with and that is no longer kept up."""

    def __setstate__(self, state):
        self.x = state["x"] if isinstance(state, dict) and "x" in state else state


class Reader(pickle.Unpickler):
    """Opens only arrays: anything else a pickle could name is refused, as unpickling can run code."""
    GOOD = {("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
        ("scipy.sparse.csc", "csc_matrix"), ("scipy.sparse._csc", "csc_matrix"), ("_codecs", "encode"), ("copy_reg", "_reconstructor"),
        ("copyreg", "_reconstructor"), ("__builtin__", "object"), ("builtins", "object"),
        ("__builtin__", "set"), ("builtins", "set"), ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
        ("numpy._core.numeric", "_frombuffer"), ("numpy.core.numeric", "_frombuffer")}

    def find_class(self, module, name):
        if module.split(".")[0] == "chumpy":
            return Plain
        if (module, name) not in self.GOOD:
            raise pickle.UnpicklingError(f"{module}.{name} does not belong in a head model")
        if name == "csc_matrix":
            return sp.csc_matrix
        return super().find_class(module, name)


def read(path):
    with open(path, "rb") as f:
        d = Reader(f, encoding="latin1").load()
    plain = lambda v: plain(v.x) if isinstance(v, Plain) else v
    return {k: plain(v) for k, v in d.items()}


def make(pkl=PKL, assets=ASSETS, out=OUT):
    for p in (pkl, assets):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}: see 'Face' in the README for what to get and where it goes")
    d = read(pkl)
    v, S = np.asarray(d["v_template"], float), np.asarray(d["shapedirs"], float)
    J = d["J_regressor"]
    J = np.asarray(J.todense() if sp.issparse(J) else J, float)
    w = np.asarray(d["weights"], float)
    a = np.load(assets)
    # skin of the head, jaw and upper throat: no shoulders, no neck that bends
    use = (np.arange(len(v)) < BALLS[0, 0]) & (w[:, 1:].sum(1) > .6) & (v[:, 1] > -.105)
    np.savez(out, template=v, shape=S[..., :300], expr=S[..., 300:400], faces=np.asarray(d["f"]).astype(np.int64), use=use, balls=BALLS,
        jaw_weight=w[:, JAW].astype(np.float32), jaw_joint=J[JAW] @ v, jaw_joint_dirs=np.einsum("v,vck->ck", J[JAW], S[..., :300]),
        uvs=a["uvs"].astype(np.float32), uv_faces=a["uv_faces"].astype(np.int32))
    print(f"{out}: {use.sum()} vertices of head and jaw")


if __name__ == "__main__":
    make()
