"""Command line: python -m scan3d <command> ...

  setup                      download the small detector/segmenter weights
  enroll NAME --photos ...   teach the tool who NAME is from face photos
  enroll NAME --video V      list the people in a video (writes a contact sheet)
  enroll NAME --video V --pick 2 5   ...and pick which tracks are NAME
  add NAME VIDEO...          extract observations of NAME from videos
  fit NAME                   (re)fit the body shape to all observations
  hair NAME [--describe]     measure (and optionally have Claude describe) the hair
  export NAME                write body.npz / body.obj / measurements / hair.json
  update NAME VIDEO...       add + fit + hair + export in one go
  blender NAME               open Blender and build the body + hair groom
  register NAME              Sapiens maps + per-frame camera and pose (for avatar)
  hands NAME [FIT...]        hand close-up keypoints; finger error of fits
  avatar NAME [--eval-only]  train the Gaussian avatar (experimental, needs gsplat)
  compare NAME TAG...        test runs of the avatar (avatar --tag) side by side
  mesh NAME [--voxel M]      the avatar as a coloured mesh (mesh.ply, clothes and hair included)
  face NAME FIT              eyelids, gaze, lips, teeth and skin for a solved head shape (experimental)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

from .paths import DOWNLOADS, MODELS, ROOT, SMPLX_DIR, find_blender, subject_dir



def cmd_setup(a):
    MODELS.mkdir(exist_ok=True)
    SMPLX_DIR.mkdir(exist_ok=True)
    for name, (url, min_size) in DOWNLOADS.items():
        p = MODELS / name
        if p.exists() and p.stat().st_size >= min_size:
            print(f"ok       {name}")
            continue
        print(f"download {name}")
        tmp = p.with_suffix(p.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        if tmp.stat().st_size < min_size:
            tmp.unlink()
            raise RuntimeError(f"{name}: download too small, URL may have changed: {url}")
        tmp.replace(p)
    have = sorted(x.name for x in SMPLX_DIR.glob("SMPLX_*.npz"))
    print(f"SMPL-X models in {SMPLX_DIR}: {have or 'NONE - see README (needs free registration)'}")
    print("YOLO weights download automatically the first time you run `add`.")
    try:
        from . import gsplat_env
        for f in gsplat_env.patch():
            print(f"patched  gsplat/{f} (Windows build fix)")
    except ImportError:
        print("gsplat not installed: the avatar step won't be available")


def cmd_enroll(a):
    from .identity import FaceEmbedder, Gallery
    import cv2
    subj = subject_dir(a.name)
    gal = Gallery(subj / "gallery.npy")
    if a.photos:
        fe = FaceEmbedder()
        added = []
        for p in a.photos:
            img = cv2.imread(str(p))
            fs = fe.faces(img) if img is not None else []
            if not fs:
                print(f"{p}: no face found")
                continue
            r, emb = max(fs, key=lambda t: t[0][2] * t[0][3])
            added.append(emb)
            print(f"{p}: face {int(r[2])}px")
        if added:
            gal.add(np.stack(added)); gal.save()
        print(f"gallery now has {len(gal)} faces")
        return
    if not a.video:
        sys.exit("enroll needs --photos or --video")
    cand = subj / "enroll_candidates.npz"
    if a.pick:
        d = np.load(cand, allow_pickle=True)
        clusters = d["clusters"].item()
        for c in a.pick:
            if c not in clusters:
                sys.exit(f"no cluster {c}; candidates: {sorted(clusters)}")
            gal.add(np.stack(clusters[c]))
        gal.save()
        # everyone not picked is "someone else": it lets close calls be decided
        from .identity import Others
        oth = Others(subj / "others.npz")
        for c, embs in clusters.items():
            if c not in a.pick and len(embs) >= 5:
                oth.add(np.stack(embs), gallery=gal)
        oth.save()
        print(f"gallery now has {len(gal)} faces; {len(np.unique(oth.labels))} other people known")
        return
    from .observe import Detectors, track_video
    det = Detectors()
    tr = track_video(det, Path(a.video), sample_fps=4, keep_masks=False)
    faces = {t: v for t, v in tr["faces"].items() if len(v) >= 2}
    if not faces:
        sys.exit("no faces found in that video")
    # Camera cuts split one person into many tracks: group tracks by face.
    clusters = []  # [sum_embedding, [track ids], [embeddings]]
    for t in sorted(faces, key=lambda t: -len(faces[t])):
        e = np.mean(faces[t], 0)
        e /= np.linalg.norm(e)
        best, sim = None, 0.45
        for c in clusters:
            s = float(e @ (c[0] / np.linalg.norm(c[0])))
            if s > sim:
                best, sim = c, s
        if best is None:
            clusters.append([e.copy(), [t], list(faces[t])])
        else:
            best[0] += e; best[1].append(t); best[2] += faces[t]
    clusters.sort(key=lambda c: -len(c[2]))
    clusters = clusters[:12]
    rows = []
    for k, (_, tids, embs) in enumerate(clusters):
        tids = sorted(tids, key=lambda t: -len(faces[t]))[:6]
        tiles = [cv2.resize(tr["thumbs"][t], (128, 128)) for t in tids]
        tiles += [np.zeros((128, 128, 3), np.uint8)] * (6 - len(tiles))
        label = np.zeros((128, 150, 3), np.uint8)
        cv2.putText(label, f"#{k}", (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
        cv2.putText(label, f"{len(embs)} faces", (8, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.putText(label, f"{len(clusters[k][1])} shots", (8, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        rows.append(np.hstack([label] + tiles))
    cv2.imwrite(str(subj / "enroll_candidates.jpg"), np.vstack(rows))
    np.savez(cand, clusters=np.array({k: c[2] for k, c in enumerate(clusters)}, dtype=object))
    print(f"wrote {subj / 'enroll_candidates.jpg'} ({len(clusters)} people)")
    print(f"then: python -m scan3d enroll {a.name} --video \"{a.video}\" --pick <# numbers>")


def cmd_add(a):
    from .observe import Detectors, observe_video
    det = Detectors()
    subj = subject_dir(a.name)
    for v in a.videos:
        observe_video(det, Path(v), subj, sample_fps=a.sample_fps, max_frames=a.max_frames,
                      force=a.force)


def cmd_fit(a):
    from .body_fit import run_fit
    run_fit(subject_dir(a.name), gender=a.gender, height_cm=a.height, focal_mult=a.focal,
            iters=a.iters, clothes_slack_cm=a.clothes_slack, detail_iters=a.detail_iters)


def cmd_hmr(a):
    from .hmr import run_hmr
    run_hmr(subject_dir(a.name))


def cmd_sapiens(a):
    from .sapiens import run_sapiens
    run_sapiens(subject_dir(a.name))


def sapiens_stale(sub):
    """True if some video's Sapiens maps don't cover exactly its observed frames."""
    for f in (sub / "obs").glob("*.npz"):
        s = sub / "sapiens" / f.name
        if not s.exists() or list(np.load(s)["frame"]) != list(np.load(f, allow_pickle=True)["frame"]):
            return True
    return False


def cmd_camera(a):
    from .sapiens import run_sapiens
    from .camera import run_camera
    sub = subject_dir(a.name)
    if sapiens_stale(sub):
        run_sapiens(sub)
    run_camera(sub)


def cmd_scene(a):
    from .scene import run_scene
    run_scene(subject_dir(a.name))


def cmd_register(a):
    from .sapiens import run_sapiens
    from .register import run_register
    sub = subject_dir(a.name)
    if sapiens_stale(sub):
        run_sapiens(sub)
    from .scene import run_scene
    run_scene(sub)
    from .hands import hand_report, run_hand_crops
    run_hand_crops(sub)
    run_register(sub)
    hand_report(sub, "fit_unregistered.pt")
    hand_report(sub, "fit.pt")


def cmd_hands(a):
    from .hands import hand_report, run_hand_crops
    sub = subject_dir(a.name)
    run_hand_crops(sub)
    for f in a.fits or ["fit.pt"]:
        hand_report(sub, f)


def cmd_shape(a):
    from .shape import run_shape
    run_shape(subject_dir(a.name), epochs=a.epochs)


def cmd_avatar(a):
    from .avatar import evaluate, run_avatar
    settings = {}
    for kv in a.set or []:
        k, sep, v = kv.partition("=")
        if not sep:
            raise SystemExit(f"--set wants NAME=VALUE, got {kv!r}")
        settings[k.strip()] = v.strip()
    if a.eval_only:
        evaluate(subject_dir(a.name), tag=a.tag, quick=a.quick, settings=settings)
    elif not run_avatar(subject_dir(a.name), steps=a.steps, fresh=a.fresh, tag=a.tag, settings=settings,
                        quick=a.quick):
        raise SystemExit(3)      # paused: not finished, so a script running steps after this one stops here


def cmd_compare(a):
    from .avatar import compare_runs
    compare_runs(subject_dir(a.name), a.tags)


def cmd_pause(a):
    from .avatar import PAUSE_FILE
    folder = subject_dir(a.name) / "avatar"
    (folder / PAUSE_FILE).touch()
    print(f"asked the avatar training of {a.name} to save its state and stop (within a step or two); "
          f"`avatar {a.name}` with the same --steps continues it")


def cmd_mesh(a):
    from .mesh import run_mesh
    run_mesh(subject_dir(a.name), voxel=a.voxel)


def cmd_face(a):
    from .face.stages import run
    edges = [float(x) for x in a.lower_edges.split(",")] if a.lower_edges else None
    run(subject_dir(a.name), a.fit, a.first, a.last, a.tag, edges, a.gnm_expressions)


def cmd_hair(a):
    from .hair import run_hair
    run_hair(subject_dir(a.name), describe=a.describe)


def cmd_export(a):
    from .export import run_export
    run_export(subject_dir(a.name))


def cmd_texture(a):
    from .texture import run_texture
    run_texture(subject_dir(a.name))


def cmd_update(a):
    cmd_add(a)
    from .paths import MODELS
    if (MODELS / "multihmr" / "multiHMR_896_L.pt").exists():
        cmd_hmr(a)
    if (MODELS / "sapiens2" / "pointmap").exists() and (MODELS / "sapiens2" / "seg").exists():
        cmd_camera(a)
    cmd_fit(a)
    if (MODELS / "sapiens2" / "normal").exists() and (MODELS / "sapiens2" / "pose").exists():
        cmd_register(a)
    cmd_hair(a)
    cmd_export(a)
    cmd_texture(a)


def cmd_blender(a):
    exp = subject_dir(a.name) / "export"
    if not (exp / "body.npz").exists():
        sys.exit("run `export` first")
    script = ROOT / "blender" / "import_scan.py"
    subprocess.Popen([a.blender or find_blender(), "--python", str(script), "--", str(exp)])


def main(argv=None):
    p = argparse.ArgumentParser(prog="scan3d", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup").set_defaults(fn=cmd_setup)

    e = sub.add_parser("enroll")
    e.add_argument("name")
    e.add_argument("--photos", nargs="+")
    e.add_argument("--video")
    e.add_argument("--pick", nargs="+", type=int)
    e.set_defaults(fn=cmd_enroll)

    def add_args(s):
        s.add_argument("videos", nargs="+")
        s.add_argument("--sample-fps", type=float, default=3.0)
        s.add_argument("--max-frames", type=int, default=150, help="per video")
        s.add_argument("--force", action="store_true", help="re-process known videos")

    def fit_args(s):
        s.add_argument("--height", type=float, help="known height in cm (fixes absolute scale)")
        s.add_argument("--gender", default="neutral", choices=["neutral", "male", "female"])
        s.add_argument("--detail-iters", type=int, default=0,
                       help="EXPERIMENTAL outline-only per-vertex detail (distorts shape; off by default)")
        s.add_argument("--focal", type=float, default=0.9,
                       help="focal length / longest image side (phone main camera ~0.75-0.9)")
        s.add_argument("--iters", type=int, default=400)
        s.add_argument("--clothes-slack", type=float, default=3.0,
                       help="how far (cm) clothing may stand off the body; raise for baggy clothes")

    s = sub.add_parser("add"); s.add_argument("name"); add_args(s); s.set_defaults(fn=cmd_add)
    s = sub.add_parser("hmr", help="learned per-frame body estimates (Multi-HMR) to start the fit from")
    s.add_argument("name"); s.set_defaults(fn=cmd_hmr)
    s = sub.add_parser("sapiens", help="per-frame body-part labels and surface normals (Sapiens 2)")
    s.add_argument("name"); s.set_defaults(fn=cmd_sapiens)
    s = sub.add_parser("scene", help="find held objects (guitar, mic) and cross-fade frames")
    s.add_argument("name"); s.set_defaults(fn=cmd_scene)
    s = sub.add_parser("camera", help="estimate each frame's zoom (focal length) with Sapiens 2")
    s.add_argument("name"); s.set_defaults(fn=cmd_camera)
    s = sub.add_parser("register", help="refine every frame's pose against Sapiens 2 (sharper textures)")
    s.add_argument("name"); s.set_defaults(fn=cmd_register)
    s = sub.add_parser("shape", help="fit the body shape (betas + smooth surface detail) to all frames")
    s.add_argument("name"); s.add_argument("--epochs", type=int, default=60); s.set_defaults(fn=cmd_shape)
    s = sub.add_parser("hands", help="finger keypoints from hand close-ups, and how well a fit matches them")
    s.add_argument("name"); s.add_argument("fits", nargs="*", help="fit files to measure (default fit.pt)")
    s.set_defaults(fn=cmd_hands)
    s = sub.add_parser("avatar", help="Gaussian avatar of the person as filmed (clothes and hair included)")
    s.add_argument("name"); s.add_argument("--steps", type=int, default=15000)
    s.add_argument("--eval-only", action="store_true", help="only judge and render a trained avatar")
    s.add_argument("--fresh", action="store_true",
                   help="start over, ignoring a saved training state (by default a paused or interrupted run "
                        "continues from its last save)")
    s.add_argument("--tag", help="a test run: kept in avatar/runs/TAG/, leaving the main avatar alone")
    s.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="change one of scan3d/avatar.py's constants for this run (repeatable), e.g. "
                        "--set HAND_SURFACE=0")
    s.add_argument("--quick", action="store_true", help="score only the held-out frames")
    s.set_defaults(fn=cmd_avatar)
    s = sub.add_parser("compare", help="scores and pictures of avatar test runs side by side")
    s.add_argument("name"); s.add_argument("tags", nargs="+")
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("pause", help="make a running avatar training save its state and stop; "
                                     "`avatar NAME` continues it later (exit code 3 while paused)")
    s.add_argument("name")
    s.set_defaults(fn=cmd_pause)
    s = sub.add_parser("mesh", help="the trained avatar as a coloured mesh, for Blender")
    s.add_argument("name")
    s.add_argument("--voxel", type=float, default=0.003, help="detail size in metres (default 0.003)")
    s.set_defaults(fn=cmd_mesh)
    from .face.stages import ORDER
    s = sub.add_parser("face", help="the head and face from the videos: shape, eyes, lips, teeth and skin (see face/stages.py)")
    s.add_argument("name"); s.add_argument("fit", nargs="?", default="face", help="name of the head's solve, without .npz (default: face)")
    s.add_argument("--from", dest="first", choices=ORDER, help="first stage to run (default: the first, or the one after the solve if that is there)")
    s.add_argument("--to", dest="last", choices=ORDER, default=ORDER[-1], help="last stage to run")
    s.add_argument("--tag", default="", help="ending for the name of the skin map")
    s.add_argument("--lower-edges", help="seven edges of the lower front teeth in mm from the middle, read off a photo "
                                         "(comma separated; use --lower-edges=-20,...)")
    s.add_argument("--gnm-expressions", action="store_true",
                   help="take the expression of every shot from GNM's own fit (needs its Python environment)")
    s.set_defaults(fn=cmd_face)
    s = sub.add_parser("fit"); s.add_argument("name"); fit_args(s); s.set_defaults(fn=cmd_fit)
    s = sub.add_parser("hair"); s.add_argument("name")
    s.add_argument("--describe", action="store_true",
                   help="send a few head crops to Claude for a style description")
    s.set_defaults(fn=cmd_hair)
    s = sub.add_parser("export"); s.add_argument("name"); s.set_defaults(fn=cmd_export)
    s = sub.add_parser("texture", help="bake a skin texture from the video frames")
    s.add_argument("name")
    s.set_defaults(fn=cmd_texture)
    s = sub.add_parser("update"); s.add_argument("name"); add_args(s); fit_args(s)
    s.add_argument("--describe", action="store_true")
    s.set_defaults(fn=cmd_update)
    s = sub.add_parser("blender"); s.add_argument("name")
    s.add_argument("--blender", help="path to blender (default: SCAN3D_BLENDER, the PATH, or the usual folders)")
    s.set_defaults(fn=cmd_blender)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
