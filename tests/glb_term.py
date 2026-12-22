"""CPU check of the glTF export (scan3d/glb.py): a body written to .glb and read back must give the same
mesh, a skeleton whose rest transforms invert the bind matrices, weights that sum to one, the expression shape
keys, and, posed from the file's data alone (node translations, bind matrices, joints and weights), the same
vertices as the body model's own skinning (its pose-dependent corrections left out, which glTF can't hold).

    python tests/glb_term.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scan3d.body_model import SMPLXLite, axis_angle_to_matrix   # noqa: E402
from scan3d.glb import body_model_glb, read_glb              # noqa: E402
from scan3d.paths import smplx_path                             # noqa: E402

torch.manual_seed(0)
model = SMPLXLite(smplx_path("neutral"), num_betas=16)
betas = torch.randn(1, 16) * 0.8
offs = 0.003 * torch.randn(model.v_template.shape[0], 3)
ok = True


def check(name, value, limit):
    global ok
    good = value <= limit
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {name}: {value:.3g} (limit {limit:g})")


# a pose with every joint turned a little, the body, arms and fingers more
pose = 0.25 * torch.randn(1, 55, 3)
pose[0, 16:22] *= 3
with torch.no_grad():
    out = model(betas, pose[:, 0], pose[:, 1:22], extra=pose[:, 22:], offsets=offs, lbs=True)
    v_rest = model.shaped(betas)[0][0] + offs
    ref = (torch.einsum("vik,vk->vi", out.Tv[0, :, :3, :3], v_rest) + out.Tv[0, :, :3, 3]).numpy()   # skinning only
    full = out.vertices[0].numpy()                                                                       # with corrections
    R = axis_angle_to_matrix(pose[0]).numpy()

with tempfile.TemporaryDirectory() as d:
    for k in (8, 4):
        p = Path(d) / f"body{k}.glb"
        body_model_glb(p, model, betas, offs, influences=k)
        doc, acc = read_glb(p)
        prim = doc["meshes"][0]["primitives"][0]
        a = prim["attributes"]
        V = acc(a["POSITION"]).astype(np.float64)
        F = acc(prim["indices"]).reshape(-1, 3)
        joints = np.concatenate([acc(a[f"JOINTS_{s}"]) for s in range(k // 4)], 1).astype(np.int64)
        weights = np.concatenate([acc(a[f"WEIGHTS_{s}"]) for s in range(k // 4)], 1).astype(np.float64)
        skin = doc["skins"][0]
        ibm = acc(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)   # stored column-major
        nodes = doc["nodes"]
        jn = skin["joints"]
        parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
        if k == 8:
            check("rest vertices vs the body model (mm)", float(np.abs(V - v_rest.numpy()).max() * 1000), 1e-3)
            check("faces unchanged", float((F != model.faces).sum()), 0)
            check("weights sum to one", float(np.abs(weights.sum(1) - 1).max()), 1e-5)
            # each joint's rest transform (its translations up the tree) times its bind matrix: identity
            G = {}
            for i, n in enumerate(jn):
                t, m = np.array(nodes[n]["translation"]), n
                while m in parent:
                    m = parent[m]
                    t = t + np.array(nodes[m]["translation"])
                G[i] = t
            err = max(np.abs(np.eye(4)[None] - np.stack([np.block([[np.eye(3), G[i][:, None]], [np.zeros((1, 3)), 1]])
                                                         @ ibm[i] for i in range(len(jn))])).max(), 0)
            check("rest transform x bind matrix = identity", float(err), 1e-5)
            names = doc["meshes"][0]["extras"]["targetNames"]
            dz = acc(prim["targets"][3]["POSITION"])
            check(f"{len(names)} expression shape keys, the 4th as the model's", float(np.abs(dz - model.exprdirs[:, :, 3].numpy()).max()), 1e-6)
        # pose from the file's own data: each joint turned by R, placed by the node translations
        idx = {n: i for i, n in enumerate(jn)}
        Gw = [None] * len(jn)
        for i, n in enumerate(jn):   # the joints are listed parents first
            L = np.eye(4)
            L[:3, :3] = R[i]
            L[:3, 3] = nodes[n]["translation"]
            Gw[i] = L if n not in parent else Gw[idx[parent[n]]] @ L
        M = np.stack(Gw) @ ibm                                   # (J,4,4) skinning matrices
        Mv = np.einsum("vk,vkij->vij", weights, M[joints])
        posed = np.einsum("vij,vj->vi", Mv[:, :3, :3], V) + Mv[:, :3, 3]
        e = np.linalg.norm(posed - ref, axis=1) * 1000
        lim = 0.05 if k == 8 else 15
        check(f"{k} joints per vertex: posed from the file vs the model's skinning, worst (mm)", float(e.max()), lim)
        print(f"     median {np.median(e):.3f} mm, 99th percentile {np.percentile(e, 99):.3f} mm, "
              f"file size {p.stat().st_size / 1e6:.1f} MB")
        if k == 8:
            c = np.linalg.norm(posed - full, axis=1) * 1000
            print(f"     (for information: the corrections glTF can't hold move vertices by median {np.median(c):.1f} mm, "
                  f"worst {c.max():.1f} mm in this pose)")
    try:   # an independent reader, if installed
        import trimesh
        sc = trimesh.load(Path(d) / "body8.glb", force="scene")
        g = list(sc.geometry.values())[0]
        check("an independent reader (trimesh) sees the same vertex count", float(abs(len(g.vertices) - len(V))), 0)
    except ImportError:
        pass

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
