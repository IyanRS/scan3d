"""Build the scanned body (rigged) and a starter hair groom in Blender.

Run:  blender --python blender/import_scan.py -- <subjects/NAME/export>
 or:  python -m scan3d blender NAME
Add --background after `blender` to build and save without opening the UI.

Creates:
  Body      mesh in rest (T) pose, skinned to BodyRig (55 SMPL-X joints)
  BodyRig   armature; pose it like any rig
  Hair      hair-curves object (guide strands) parented to the head bone,
            with a Principled Hair BSDF coloured from the measured hair colour
and saves <export>/scan.blend. Hair parameters come from hair.json["groom"];
edit that file and re-run to iterate, or groom further in Sculpt mode.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

N_STRANDS = 4000
POINTS = 24
SEED = 7


def to_blender(a):
    """SMPL-X (x, y-up, z-front) -> Blender (x, z-up, front = -y)."""
    a = np.asarray(a, np.float64)
    return np.stack([a[..., 0], -a[..., 2], a[..., 1]], -1)


def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)


# ------------------------------------------------------------------- body
def apply_texture(me, mat, bsdf, exp):
    """UVs (one per face corner, same face order) + the baked skin texture."""
    uv = np.load(exp / "uv.npz")["uv"]                     # (F,3,2)
    layer = me.uv_layers.new(name="UVMap")
    loops = np.array([p.loop_indices[:] for p in me.polygons])
    flat = np.zeros((len(me.loops), 2), np.float32)
    flat[loops.reshape(-1)] = uv.reshape(-1, 2)
    layer.data.foreach_set("uv", flat.ravel())
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(exp / "texture_albedo.png"))
    tex.location = (-400, 300)
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    # skin: a little subsurface scattering, coloured by the texture
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.15
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
        bsdf.inputs["Subsurface Scale"].default_value = 0.01


def build_body(d, exp=None):
    verts = to_blender(d["vertices"])
    faces = d["faces"].tolist()
    me = bpy.data.meshes.new("Body")
    me.from_pydata(verts.tolist(), [], faces)
    me.update()
    me.shade_smooth()
    body = bpy.data.objects.new("Body", me)
    bpy.context.collection.objects.link(body)

    mat = bpy.data.materials.new("Skin")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.8, 0.6, 0.5, 1)
        bsdf.inputs["Roughness"].default_value = 0.5
    me.materials.append(mat)
    if exp is not None and (exp / "uv.npz").exists() and (exp / "texture_albedo.png").exists():
        apply_texture(me, mat, bsdf, exp)

    names = [str(n) for n in d["joint_names"]]
    joints = to_blender(d["joints"])
    parents = d["parents"].tolist()
    arm_data = bpy.data.armatures.new("BodyRig")
    arm = bpy.data.objects.new("BodyRig", arm_data)
    bpy.context.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    children = {i: [c for c, p in enumerate(parents) if p == i] for i in range(len(names))}
    bones = []
    for i, n in enumerate(names):
        b = arm_data.edit_bones.new(n)
        head = Vector(joints[i])
        if children[i]:
            tail = Vector(np.mean([joints[c] for c in children[i]], 0))
            if n in ("pelvis", "spine3", "neck", "head") or (tail - head).length < 0.01:
                tail = head + Vector((0, 0, 0.08 if n != "head" else 0.15))
        elif parents[i] >= 0:
            direction = head - Vector(joints[parents[i]])
            tail = head + direction.normalized() * max(direction.length * 0.5, 0.015)
        else:
            tail = head + Vector((0, 0, 0.1))
        b.head, b.tail = head, tail
        bones.append(b)
    for i, p in enumerate(parents):
        if p >= 0:
            bones[i].parent = bones[p]
    bpy.ops.object.mode_set(mode="OBJECT")

    sj, sw = d["skin_joints"], d["skin_weights"]
    groups = [body.vertex_groups.new(name=n) for n in names]
    for v in range(len(verts)):
        for k in range(sj.shape[1]):
            if sw[v, k] > 1e-3:
                groups[int(sj[v, k])].add([v], float(sw[v, k]), "REPLACE")
    mod = body.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    body.parent = arm
    return body, arm, verts, joints, {n: i for i, n in enumerate(names)}


# ------------------------------------------------------------------- hair
def scalp_faces(verts, faces, d, jn, groom):
    """Faces of the head that hair grows from, plus the head sphere (c, R)."""
    sj, sw = d["skin_joints"], d["skin_weights"]
    head_ids = {jn["head"], jn["jaw"], jn["left_eye"], jn["right_eye"]}
    is_head = np.array([sw[v, 0] > 0.5 and int(sj[v, 0]) in head_ids for v in range(len(verts))])
    hv = verts[is_head]
    eye_z = (verts[0, 2] * 0 + (to_blender(d["joints"])[jn["left_eye"], 2]))
    upper = hv[hv[:, 2] > eye_z - 0.02]
    c = upper.mean(0)
    c[2] = eye_z + 0.01
    R = float(np.median(np.linalg.norm(upper - c, axis=1)))
    u = (verts - c) / np.linalg.norm(verts - c, axis=1, keepdims=True)
    up, front, side = u[:, 2], -u[:, 1], np.abs(u[:, 0])
    hairline = 0.55 if groom.get("bangs", "none") == "none" else 0.5
    scalp = is_head & ((up > -0.15) | ((front < -0.2) & (up > -0.6)))
    scalp &= ~((front > 0.3) & (up < hairline))                     # face
    scalp &= ~((side > 0.7) & (up < 0.25) & (up > -0.35) & (front > -0.35))  # ears
    f = np.asarray(faces)
    keep = scalp[f].all(1)
    return f[keep], c, R


def sample_roots(verts, faces, n, rng):
    a, b, cc = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cross = np.cross(b - a, cc - a)
    area = np.linalg.norm(cross, axis=1)
    pick = rng.choice(len(faces), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    pts = (1 - s)[:, None] * a[pick] + (s * (1 - r2))[:, None] * b[pick] + (s * r2)[:, None] * cc[pick]
    nrm = cross[pick] / area[pick, None]
    return pts, nrm


def grow(root, normal, flow, length, groom, ctx, rng):
    """Integrate one strand: start along the scalp, then gravity + collisions."""
    c, R, bvh, tie = ctx["c"], ctx["R"], ctx["bvh"], ctx.get("tie")
    vol = groom["volume"]
    layer = rng.random() * vol
    step = length / (POINTS - 1)
    p = Vector(root)
    n = Vector(normal)
    t = Vector(flow)
    t = (t - n * t.dot(n)).normalized() if (t - n * t.dot(n)).length > 1e-6 else Vector((0, 1, 0))
    direction = (t + n * (0.15 + 2 * vol)).normalized()  # a little lift, more for big volume
    pts = [p.copy()]
    short = groom["bottom_below_shoulder_m"] is None
    gravity = 0.08 if short else 0.35
    for k in range(1, POINTS):
        if tie is not None:  # tied styles: head toward the tie point first
            to_tie = Vector(tie) - p
            if to_tie.length > 0.02 and not ctx["passed_tie"]:
                direction = (direction * 0.3 + to_tie.normalized()).normalized()
            else:
                ctx["passed_tie"] = True
                gravity = 0.6
        direction = (direction + Vector((0, 0, -gravity))).normalized()
        p = p + direction * step
        # stay outside the head (+ a hair layer) ...
        off = p - Vector(c)
        min_r = R + 0.004 + layer
        if off.length < min_r:
            p = Vector(c) + off.normalized() * min_r
        # ... and outside the body
        loc, nrm, _, dist = bvh.find_nearest(p)
        if loc is not None and (p - loc).dot(nrm) < 0.004 + layer * 0.5:
            p = loc + nrm * (0.004 + layer * 0.5)
        if short:  # short hair hugs the scalp: limit distance from the real surface
            loc, nrm, _, dist = bvh.find_nearest(p)
            max_off = 0.006 + layer + groom["top_length_m"] * 0.3
            if loc is not None and (p - loc).dot(nrm) > max_off:
                p = loc + nrm * max_off
        direction = (p - pts[-1]).normalized() if (p - pts[-1]).length > 1e-6 else direction
        pts.append(p.copy())
    ctx["passed_tie"] = False
    return np.array([tuple(q) for q in pts])


def add_texture(pts, groom, rng):
    A, P = groom["curl_amplitude_m"], groom["curl_period_m"]
    if A <= 0 or P <= 0:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    tang = np.gradient(pts, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    ref = np.array([0.0, 0.0, 1.0])
    b1 = np.cross(tang, ref)
    bad = np.linalg.norm(b1, axis=1) < 1e-3
    b1[bad] = np.cross(tang[bad], [1.0, 0, 0])
    b1 /= np.linalg.norm(b1, axis=1, keepdims=True)
    b2 = np.cross(tang, b1)
    ph = rng.random() * 2 * math.pi
    ramp = np.clip(s / 0.03, 0, 1)[:, None]
    w = 2 * math.pi * s / P + ph
    helix = groom["texture"] in ("curly", "coily")
    off = np.sin(w)[:, None] * b1 + (np.cos(w)[:, None] * b2 if helix else 0)
    return pts + A * ramp * off


def strand_length(root, front, up, groom, ctx):
    """How long a strand from this root should be."""
    sh_z, eye_z = ctx["shoulder_z"], ctx["eye_z"]
    bangs = groom["bangs"]
    in_fringe = front > 0.3 and up > 0.2
    if in_fringe and bangs != "none":
        reach = {"short_straight": eye_z + 0.025, "long_straight": eye_z - 0.01,
                 "side_swept": eye_z + 0.015, "curtain": eye_z - 0.04}[bangs]
        return max(root[2] - reach, 0.03) * 1.25, True
    if groom["bottom_below_shoulder_m"] is None:
        return max(groom["top_length_m"], 0.006), False
    end_z = sh_z - groom["bottom_below_shoulder_m"]
    # strands travel around the head, so they need more than the vertical drop
    return max((root[2] - end_z) * 1.2 + 0.03, groom["top_length_m"]), False


def build_hair(verts, faces, d, jn, groom, arm, body):
    rng = np.random.default_rng(SEED)
    sf, c, R = scalp_faces(verts, faces, d, jn, groom)
    if len(sf) == 0 or groom.get("style") == "bald":
        print("no scalp/bald: skipping hair")
        return None
    joints = to_blender(d["joints"])
    ctx = {"c": c, "R": R, "passed_tie": False,
           "bvh": BVHTree.FromPolygons(verts.tolist(), np.asarray(faces).tolist()),
           "shoulder_z": float((joints[jn["left_shoulder"], 2] + joints[jn["right_shoulder"], 2]) / 2),
           "eye_z": float(joints[jn["left_eye"], 2])}
    style = groom.get("style", "loose")
    if style == "ponytail":
        ctx["tie"] = c + np.array([0, R * 1.05, -0.15 * R])
    elif style == "bun":
        ctx["tie"] = c + np.array([0, R * 0.85, 0.35 * R])
    part = groom.get("part", "none")
    part_x = {"center": 0.0, "left": 0.4 * R, "right": -0.4 * R}.get(part)  # +x = person's left
    roots, normals = sample_roots(verts, sf, N_STRANDS, rng)
    strands = []
    for root, n in zip(roots, normals):
        u = (root - c) / np.linalg.norm(root - c)
        front, up = -u[1], u[2]
        length, fringe = strand_length(root, front, up, groom, ctx)
        if style == "bun":
            length = min(length, 0.25)
        # flow direction: away from the parting on top, backwards otherwise
        flow = np.array([0.0, 0.6, -1.0])                         # back and down
        if fringe:
            flow = np.array([0.0, -1.0, -0.6])                    # fringe falls forward
            if groom["bangs"] == "side_swept":
                flow[0] = -1.0 if part == "left" else 1.0
            elif groom["bangs"] == "curtain":
                flow[0] = np.sign(root[0]) * 1.2
        elif part_x is not None and up > 0.45:
            flow = np.array([np.sign(root[0] - part_x + 1e-6) * 1.5, 0.2, -0.4])
        elif front > 0.2:
            # front hairline without a fringe: up and back over the top first
            # ("down" on the forehead would hang the strand over the face)
            flow = np.array([0.0, 1.0, 0.3])
        pts = grow(root, n, flow, length, groom, ctx, rng)
        strands.append(add_texture(pts, groom, rng))

    hc = bpy.data.hair_curves.new("Hair")
    hc.add_curves([POINTS] * len(strands))
    pos = np.concatenate(strands).astype(np.float32)
    hc.attributes["position"].data.foreach_set("vector", pos.ravel())
    rad = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT")
    taper = np.linspace(4e-5, 1e-5, POINTS, dtype=np.float32)
    rad.data.foreach_set("value", np.tile(taper, len(strands)))
    obj = bpy.data.objects.new("Hair", hc)
    bpy.context.collection.objects.link(obj)
    try:
        hc.surface = body
    except Exception:
        pass
    obj.data.materials.append(hair_material(groom))
    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = "head"
    bpy.context.view_layer.update()
    obj.matrix_world = Matrix.Identity(4)
    return obj


def hair_material(groom):
    mat = bpy.data.materials.new("Hair")
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    h = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    try:
        h.parametrization = "COLOR"
    except Exception:
        pass
    col = groom.get("color_linear", [0.05, 0.03, 0.02])
    mat.diffuse_color = (*[min(x * 1.5, 1) for x in col], 1)  # viewport (Solid mode) colour
    # a strand's colour is the absorption result of many fibres: darken slightly
    vals = {"Color": (*[max(min(x * 0.9, 1), 0) for x in col], 1),
            "Melanin": groom.get("melanin", 0.7),
            "Melanin Redness": groom.get("melanin_redness", 0.3),
            "Roughness": groom.get("roughness", 0.3), "Radial Roughness": 0.3}
    for k, v in vals.items():
        if k in h.inputs:
            h.inputs[k].default_value = v
    nt.links.new(h.outputs[0], out.inputs["Surface"])
    return mat


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not argv:
        raise SystemExit("usage: blender --python import_scan.py -- <export dir>")
    exp = Path(argv[0])
    d = dict(np.load(exp / "body.npz", allow_pickle=False))
    clear_scene()
    body, arm, verts, joints, jn = build_body(d, exp)
    hair_file = exp / "hair.json"
    if hair_file.exists():
        groom = json.loads(hair_file.read_text())["groom"]
        hair = build_hair(verts, d["faces"], d, jn, groom, arm, body)
        if hair is not None:
            print(f"hair: {len(hair.data.curves)} guide strands, style={groom.get('style')}, "
                  f"texture={groom.get('texture')}")
            if groom.get("style") in ("braids", "locs", "afro"):
                print(f"note: style '{groom['style']}' is approximated as loose hair; "
                      "see hair.json notes")
    out = exp / "scan.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print(f"saved {out}")


main()
