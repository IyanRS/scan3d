"""Bodies out to other programs: binary glTF 2.0 (.glb), which Blender, Maya, Unreal and Unity import, with the
skeleton, the skinning weights and the facial expressions (as shape keys / morph targets).

Written straight from the glTF 2.0 specification (Khronos): a JSON description and one binary buffer, no extra
library. What glTF can't hold: the body model's pose-dependent corrections (elbows, knees and shoulders keep their
shape better with them), so poses far from the rest pose bend a little more simply than in our own renders.

    python -m scan3d.glb SUBJECT [TAG] [--name body]   (the body under the clothes, from scan3d.underbody)
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

FLOAT, UINT, USHORT, UBYTE = 5126, 5125, 5123, 5121
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class _Glb:
    """Collects the binary buffer and the JSON lists while a file is put together."""

    def __init__(self):
        self.bin = bytearray()
        self.views, self.accessors = [], []

    def view(self, data: bytes, target=None) -> int:
        while len(self.bin) % 4:          # every view starts 4-byte aligned (enough for all our component types)
            self.bin.append(0)
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data))
        if target is not None:
            v["target"] = target
        self.bin += data
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, a: np.ndarray, kind: str, ctype=FLOAT, target=None, bounds=False, normalized=False) -> int:
        dt = {FLOAT: np.float32, UINT: np.uint32, USHORT: np.uint16, UBYTE: np.uint8}[ctype]
        a = np.ascontiguousarray(a, dtype=dt)
        acc = dict(bufferView=self.view(a.tobytes(), target), componentType=ctype, count=int(a.shape[0]), type=kind)
        if normalized:
            acc["normalized"] = True
        if bounds:   # required for POSITION (and morph target POSITION) accessors
            flat = a.reshape(a.shape[0], -1)
            acc["min"] = [float(x) for x in flat.min(0)]
            acc["max"] = [float(x) for x in flat.max(0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def top_influences(weights: np.ndarray, k: int):
    """The k largest skinning weights of each vertex, renormalised to sum to one (glTF reads 4 per set)."""
    idx = np.argsort(-weights, axis=1)[:, :k]
    w = np.take_along_axis(weights, idx, 1).clip(min=0)
    w = w / w.sum(1, keepdims=True).clip(min=1e-12)
    w[w < 1e-6] = 0
    idx[w == 0] = 0
    w = w / w.sum(1, keepdims=True)
    return idx, w


def split_seams(faces, face_uv, decimals=6):
    """glTF holds one UV per vertex: a vertex on a UV seam becomes one vertex per side.
    faces (F,3), face_uv (F,3,2) -> vmap (V',) original vertex of each new one, faces (F,3) renumbered, uv (V',2)."""
    key = np.concatenate([np.asarray(faces).reshape(-1, 1).astype(np.float64),
                          np.round(np.asarray(face_uv, np.float64).reshape(-1, 2), decimals)], 1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    return uniq[:, 0].astype(np.int64), inv.reshape(-1, 3), uniq[:, 1:].astype(np.float32)


def vertex_normals_np(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(min=1e-12)


def write_glb(path: Path, verts, faces, joints, parents, joint_names, weights, influences=8, colours=None,
              uvs=None, texture_png: bytes | None = None, morphs: dict | None = None, name="body", normals=None):
    """verts (V,3) in metres, Y up (glTF's convention too), in the rest pose the skeleton is bound in;
    faces (F,3); joints (J,3) rest positions; parents (J,), -1 for the root; weights (V,J);
    influences: 4 or 8 joints per vertex (8 uses a second set, which Blender reads; some engines take only 4);
    colours (V,3) in 0..1 (per-vertex colour) and/or uvs (V,2) with texture_png (the encoded image);
    morphs: name -> (V,3) offsets, e.g. facial expressions (shape keys in Blender);
    normals (V,3): give them when vertices were split at UV seams, so both sides shade alike."""
    verts = np.asarray(verts, np.float32)
    faces = np.asarray(faces, np.int64)
    joints = np.asarray(joints, np.float64)
    parents = np.asarray(parents, np.int64)
    weights = np.asarray(weights, np.float64)
    nj = len(joints)
    g = _Glb()

    attrs = dict(POSITION=g.accessor(verts, "VEC3", target=ARRAY_BUFFER, bounds=True),
                 NORMAL=g.accessor(vertex_normals_np(verts.astype(np.float64), faces) if normals is None else normals,
                                   "VEC3", target=ARRAY_BUFFER))
    if uvs is not None:   # glTF's texture origin is the top left: v flipped from the usual bottom-left convention
        uv = np.asarray(uvs, np.float32).copy()
        uv[:, 1] = 1 - uv[:, 1]
        attrs["TEXCOORD_0"] = g.accessor(uv, "VEC2", target=ARRAY_BUFFER)
    if colours is not None:
        attrs["COLOR_0"] = g.accessor(np.asarray(colours, np.float32).clip(0, 1), "VEC3", target=ARRAY_BUFFER)
    idx, w = top_influences(weights, influences)
    jtype = UBYTE if nj <= 256 else USHORT
    for s in range(0, influences, 4):
        attrs[f"JOINTS_{s // 4}"] = g.accessor(idx[:, s:s + 4], "VEC4", jtype, target=ARRAY_BUFFER)
        attrs[f"WEIGHTS_{s // 4}"] = g.accessor(w[:, s:s + 4], "VEC4", target=ARRAY_BUFFER)
    prim = dict(attributes=attrs, indices=g.accessor(faces.reshape(-1), "SCALAR", UINT, target=ELEMENT_ARRAY_BUFFER),
                mode=4, material=0)
    mesh = dict(name=name, primitives=[prim])
    if morphs:
        prim["targets"] = [dict(POSITION=g.accessor(np.asarray(d, np.float32), "VEC3", target=ARRAY_BUFFER,
                                                    bounds=True)) for d in morphs.values()]
        mesh["weights"] = [0.0] * len(morphs)
        mesh["extras"] = dict(targetNames=list(morphs))   # where Blender and three.js read the names

    material = dict(name=f"{name}_skin", pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, 1], metallicFactor=0.0,
                                                                     roughnessFactor=0.6))
    images, textures = [], []
    if texture_png is not None:
        images.append(dict(bufferView=g.view(texture_png), mimeType="image/png"))
        textures.append(dict(source=0, sampler=0))
        material["pbrMetallicRoughness"]["baseColorTexture"] = dict(index=0)

    # the skeleton: one node per joint, placed relative to its parent, unturned in the rest pose
    nodes = [dict(name=name, mesh=0, skin=0)]
    first = len(nodes)
    for j in range(nj):
        t = joints[j] - (joints[parents[j]] if parents[j] >= 0 else 0)
        nodes.append(dict(name=str(joint_names[j]), translation=[float(x) for x in t]))
    for j in range(nj):
        if parents[j] >= 0:
            nodes[first + parents[j]].setdefault("children", []).append(first + j)
    roots = [first + j for j in range(nj) if parents[j] < 0]
    ibm = np.tile(np.eye(4), (nj, 1, 1))
    ibm[:, :3, 3] = -joints                          # the inverse of each joint's rest transform (a translation)
    skin = dict(name=f"{name}_skeleton", joints=[first + j for j in range(nj)], skeleton=roots[0],
                inverseBindMatrices=g.accessor(ibm.transpose(0, 2, 1).reshape(nj, 16), "MAT4"))   # column-major

    doc = dict(asset=dict(version="2.0", generator="scan3d"), scene=0, scenes=[dict(nodes=[0] + roots)],
               nodes=nodes, meshes=[mesh], skins=[skin], materials=[material],
               accessors=g.accessors, bufferViews=g.views, buffers=[dict(byteLength=0)])
    if images:
        doc.update(images=images, textures=textures, samplers=[dict(magFilter=9729, minFilter=9987)])
    while len(g.bin) % 4:
        g.bin.append(0)
    doc["buffers"][0]["byteLength"] = len(g.bin)
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(g.bin))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js
    out += struct.pack("<II", len(g.bin), 0x004E4942) + bytes(g.bin)
    Path(path).write_bytes(out)
    return path


def read_glb(path: Path):
    """The JSON and the decoded accessors of a .glb (for checks)."""
    b = Path(path).read_bytes()
    magic, version, total = struct.unpack_from("<III", b, 0)
    assert magic == 0x46546C67 and version == 2 and total == len(b), "not a glTF 2.0 binary"
    jl, jt = struct.unpack_from("<II", b, 12)
    doc = json.loads(b[20:20 + jl])
    bl, bt = struct.unpack_from("<II", b, 20 + jl)
    assert jt == 0x4E4F534A and bt == 0x004E4942
    buf = b[28 + jl:28 + jl + bl]
    dt = {FLOAT: np.float32, UINT: np.uint32, USHORT: np.uint16, UBYTE: np.uint8}

    def acc(i):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        n = NCOMP[a["type"]]
        arr = np.frombuffer(buf, dt[a["componentType"]], a["count"] * n, v["byteOffset"] + a.get("byteOffset", 0))
        return arr.reshape(a["count"], n) if n > 1 else arr
    return doc, acc


def body_model_glb(path: Path, model, betas, offsets=None, n_expr=10, influences=8, colours=None, name="body",
                   face_uv=None, texture_png: bytes | None = None):
    """A fitted body (SMPL-X shape `betas`, personal `offsets` (V,3) in metres) in the model's zero pose, with its
    skeleton and skinning weights and the first n_expr facial expressions as shape keys (at coefficient 1);
    with face_uv (F,3,2) and texture_png, textured (scan3d.bake makes the maps)."""
    import torch
    from .body_model import JOINT_NAMES
    dev = model.v_template.device
    b = torch.as_tensor(np.asarray(betas, np.float32), device=dev).reshape(1, -1)
    with torch.no_grad():
        v, j = model.shaped(b)
        v, j = v[0], j[0]
        if offsets is not None:
            v = v + torch.as_tensor(np.asarray(offsets, np.float32), device=dev)
    # the skeleton from the shape alone, as the body model places it (offsets are personal detail on the surface)
    morphs = {f"expression_{k:02d}": model.exprdirs[:, :, k].cpu().numpy() for k in range(min(n_expr, model.num_expr))}
    v, faces, w = v.cpu().numpy(), model.faces, model.weights.cpu().numpy()
    nrm, uv = vertex_normals_np(v.astype(np.float64), faces), None
    if face_uv is not None:
        vmap, faces, uv = split_seams(faces, face_uv)
        v, w, nrm = v[vmap], w[vmap], nrm[vmap]
        morphs = {k: d[vmap] for k, d in morphs.items()}
        colours = None if colours is None else np.asarray(colours)[vmap]
    return write_glb(path, v, faces, j.cpu().numpy(), model.parents, JOINT_NAMES, w, influences=influences,
                     colours=colours, uvs=uv, texture_png=texture_png, morphs=morphs, name=name, normals=nrm)


def main(argv=None):
    import argparse
    import torch
    from .avatar import run_dir
    from .body_model import SMPLXLite
    from .paths import smplx_path, subject_dir
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("subject")
    ap.add_argument("tag", nargs="?", default="")
    ap.add_argument("--name", default="body", help="which saved body (scan3d.underbody writes body.pt)")
    ap.add_argument("--influences", type=int, default=8, choices=(4, 8))
    a = ap.parse_args(argv)
    d = run_dir(subject_dir(a.subject), a.tag) / "underbody"
    r = torch.load(d / f"{a.name}.pt", map_location="cpu")
    model = SMPLXLite(smplx_path("neutral"), num_betas=len(np.asarray(r["betas"]).reshape(-1)))
    out = body_model_glb(d / f"{a.name}.glb", model, r["betas"], r["offsets"], influences=a.influences)
    print(f"export: {out}")


if __name__ == "__main__":
    main()
