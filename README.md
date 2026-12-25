# scan3d: an unclothed 3D body and a hair description from ordinary videos

Feed it any number of everyday videos in which a person appears. It:

1. **Finds the person** in each video. It tracks everyone and recognises the target by face (OpenCV YuNet + SFace). Once a track is recognised, every frame of it is used, back views included. Each new video adds confirmed faces to the person's gallery, so recognition improves over time.
2. **Estimates the body under the clothes** as one SMPL-X shape shared across all frames:
   - visible skin (face, arms, legs) must be covered by the body;
   - the body must stay inside the silhouette, because clothes and hair only make it bigger;
   - clothing may stand off the body by about 3 cm at most (adjustable);
   - joints must match MediaPipe's 2D and 3D landmarks.

   Each `fit` warm-starts from the previous one, so the shape keeps improving as videos are added.
3. **Describes the hair** in numbers a script can use: where it ends relative to the shoulders, width, fringe, crown coverage and colour, measured from hair masks. Optionally, Claude also describes texture, style, parting and fringe type.
4. **Builds it in Blender**: a rigged body (55-joint armature, skinned) plus a starter hair groom (real hair curves you can sculpt) with a Principled Hair material.

The output body has no clothes and no hair, ready for clothing in Blender, Marvelous Designer and similar tools.

## Setup (once)

Create the environment with CUDA PyTorch:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the system drive is short on space, set `$env:TMP` to a folder on another drive before installing.

1. **Download the detector and segmenter weights** (about 70 MB, from Google's MediaPipe storage and OpenCV's model zoo):
   ```powershell
   .\.venv\Scripts\python.exe -m scan3d setup
   ```
   The YOLO person tracker (about 25 MB) downloads itself the first time you run `add`.
2. **Get the SMPL-X body model.** This takes a free registration, so it can't be downloaded automatically. Register at <https://smpl-x.is.tue.mpg.de>, download "SMPL-X v1.1 (NPZ)", and copy `SMPLX_NEUTRAL.npz` (optionally also `SMPLX_MALE.npz` and `SMPLX_FEMALE.npz`) into `models\smplx\`.

### The Gaussian avatar step (`avatar`)

This step uses [gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0, installed by `requirements.txt`). gsplat compiles its CUDA kernels the first time it runs, which takes about 10 minutes once. On Windows that needs:

- **Visual Studio with "Desktop development with C++"** (found automatically with `vswhere`).
- **A CUDA toolkit with the same major version as PyTorch** (13.x for the `cu130` build above) that supports your Visual Studio. Visual Studio 2026 needs CUDA 13.2 or newer. The toolkit can sit anywhere: it is found from the `CUDA_PATH_V13_*` variables its installer sets, even in a terminal opened before the install.

`scan3d` sets up the compiler environment for its own process (it changes no system settings). `scan3d setup` also applies three small Windows build fixes to the installed gsplat 1.5.3: it drops a GCC-only flag and removes a `const` from two template instantiations that MSVC can't link. It's safe to run again, and needs running again after reinstalling gsplat.

Training also uses a perceptual loss, [LPIPS](https://github.com/richzhang/PerceptualSimilarity) (BSD-2-Clause, installed by `requirements.txt`). It builds on torchvision's ImageNet VGG16 weights, which torchvision downloads to its cache (`%USERPROFILE%\.cache\torch\hub\checkpoints`, 528 MB) the first time the step runs.

## Use

```powershell
# 1. Teach it who the person is: a few clear face photos...
.\.venv\Scripts\python.exe -m scan3d enroll alex --photos face1.jpg face2.jpg
#    ...or pick them out of a video: this writes subjects\alex\enroll_candidates.jpg
.\.venv\Scripts\python.exe -m scan3d enroll alex --video clip.mp4
.\.venv\Scripts\python.exe -m scan3d enroll alex --video clip.mp4 --pick 3

# 2. Add videos, fit, analyse hair, export: run this again whenever you have more videos
.\.venv\Scripts\python.exe -m scan3d update alex D:\videos\a.mp4 D:\videos\b.mp4 --height 178

# 3. Open the result in Blender (also saved as subjects\alex\export\scan.blend)
.\.venv\Scripts\python.exe -m scan3d blender alex
```

**Experimental: reconstruction-first avatar.** After `add`, this builds a clothed, haired 3D reconstruction of the person from all frames. It uses 2D Gaussian discs that follow the fitted body's pose, trained on the frames and on Sapiens depth and normals. See [docs/ROADMAP.md](docs/ROADMAP.md).

```powershell
.\.venv\Scripts\python.exe -m scan3d register alex   # Sapiens maps, cameras, per-frame body pose
.\.venv\Scripts\python.exe -m scan3d avatar alex     # about 25 min; writes subjects\alex\avatar\turntable.jpg and heldout.jpg
```

To try a change without a full run, train short test runs side by side. Each keeps its own folder (`avatar\runs\<tag>\`) and a `summary.json` of held-out scores. `--set` changes any constant at the top of `scan3d\avatar.py` for that run only. Compare runs at the same step count: a short run scores lower than a full one, but a change that helps there usually helps in a full run too. A run repeated with another `SEED` shows how much scores move by chance.

```powershell
.\.venv\Scripts\python.exe -m scan3d avatar alex --steps 5000 --quick --tag base --set HAND_SURFACE=0
.\.venv\Scripts\python.exe -m scan3d avatar alex --steps 5000 --quick --tag hands
.\.venv\Scripts\python.exe -m scan3d compare alex base hands   # scores side by side; avatar\runs\compare_*.jpg
```

You can also run the steps one at a time: `add`, `fit`, `hair [--describe]`, `export`. Add `--help` to any command for its options.

### Outputs (`subjects\<name>\`)

| File | What it is |
|---|---|
| `fit_preview.jpg` | The fitted body (yellow dots) over sample frames: check this first |
| `fit_summary.json` | Frames used, estimated height, keypoint error |
| `export\body.obj` | The body mesh in T-pose, in metres, Y up |
| `export\body.npz` | Mesh, joints, skin weights and betas (read by the Blender script) |
| `export\measurements.json` | Height, shoulder width, inseam, chest, waist and hips |
| `hair.json` | Raw hair measurements, Claude's description, and the `groom` parameters the Blender script uses. Edit `groom` and re-run `blender` to iterate |
| `hair_crops\` | Head-and-shoulders crops with hair masks |

## Getting good results

- **Give `--height`** if you know it. A single camera can't see absolute scale (a bigger person farther away looks identical), so without it the height is a statistical guess. Proportions are measured either way.
- **Variety beats quantity.** Front, side and back views, some skin (short sleeves, shorts) and fitted clothing constrain the shape most. Baggy clothes only give an upper bound: raise `--clothes-slack` (in cm) for them.
- **Unknown lens.** `--focal` is the focal length divided by the longest image side. The default 0.9 fits typical phone main cameras; use about 1.5 or more for zoomed shots.
- **Male and female models.** `--gender male|female` uses the gendered SMPL-X model if you downloaded it; it's usually more accurate than neutral.

## Hair

`hair` always measures from the masks. `hair --describe` also sends up to six head crops to Claude (claude-opus-5-5) for texture, style, parting and fringe type. The images go to the Anthropic API, so only use it with that person's consent.

To sign in for `--describe`, run this in your own terminal:

```powershell
ant auth login   # or set ANTHROPIC_API_KEY
```

This uses a Claude Console account, which is separate from claude.ai, and usage is billed to that Console organisation. If Claude Code warns that its own login is expiring, run `/login` there first. Otherwise Claude Code may switch to this sign-in and bill that organisation.

The Blender script turns the `groom` block into about 4,000 guide strands:
- lengths are set so strands end at the measured height below the shoulders;
- a parting sets the flow direction, and the fringe gets its own length and direction;
- texture adds waves or helical curls;
- ponytail and bun use a tie point;
- strands collide with the head and body.

Treat it as a starting groom. In Blender, add the *Interpolate Hair Curves* node from the Essentials hair assets for density, then use the hair Sculpt tools. Braids, locs and afro are approximated and flagged.

## How it works

```
video ─► YOLO-seg + ByteTrack ─► face match per track ─► target frames
      ─► MediaPipe pose (33 2D + 3D landmarks) + multi-class segmentation (hair/skin/clothes)
      ─► subjects/<name>/obs/<video>.npz   (one file per video; re-used by every fit)
fit   ─► SMPL-X shape (shared) + pose per frame, optimised on the GPU
hair  ─► measurements from hair masks (+ optional Claude description) ─► hair.json
```

The code lives in `scan3d/`: `observe.py` (perception), `identity.py`, `body_model.py` (a minimal SMPL-X), `body_fit.py`, `hair.py`, `export.py`, and `blender/import_scan.py`.

Work in progress, not yet part of `update`:
- **Head**: `facefit.py` solves one head shape from many views, with `silhouette.py` (outlines) and `eyes.py` (eyelids) as evidence. `head.py`, `dense.py` and `head_shape.py` are earlier approaches to the same problem.
- **Face**: `face/` goes from the videos to a finished head: sharp close-ups, the head's shape from many of them at once, eyelids and gaze per shot, how eyes and lids look (`face/eyelook.py`), the fold of the upper lids (`face/fold.py`), the lamps mirrored in the eyes (`face/glint.py`), the expression of every shot, from its lips and brows, or if asked for (`--gnm-expressions`) as Google's GNM finds it, on this person's own head shape (`face/moves.py`; nearer at the mouth, so far worse about the eyes), lines that come and go with the face, across the forehead or between the brows (`face/creases.py`), the person's own teeth (width, gaps, turn and shape of each) and a skin map made from pictures lined up on the skin, with light taken out that the head itself can block (`face/shade.py`). Head hair, eyebrows, moustache and beard become separate strands, with clean skin under them (`face/groom.py`). The shape is solved on FLAME; all is drawn on GNM's finer mesh laid over it (`face/gnm.py`, `face/fine.py`), about 18,700 triangles for face and scalp instead of 7,200. Nothing in it is set for one person; the one thing still read by eye is the edges of the lower front teeth (`--lower-edges`, optional). Whole moments of the video are kept out and only used to judge the result. `face/stages.py` lists the steps and files. To run it after `add`:

  ```powershell
  .\.venv\Scripts\python.exe -m scan3d sapiens alex        # segmentation, keypoints and depth maps
  .\.venv\Scripts\python.exe -m scan3d.face.flame          # once: the head model, from your own FLAME file
  .\.venv\Scripts\python.exe -m scan3d.face.gnm            # once: GNM's mesh laid on it
  .\.venv\Scripts\python.exe -m scan3d face alex
  ```

  It needs three things you get yourself: FLAME 2023 (flame.is.tue.mpg.de, free registration, non-commercial) as `models/flame/flame2023.pkl`, and RealDenseFace (github.com/LinzhouLi/RealDenseFace, MIT) in `third_party/RealDenseFace` with its weights in `models/realdenseface/weights`; and the head model of GNM (github.com/google/GNM, Apache-2.0), `v4_0/gnm_head.npz`, in `models/gnm/cache`. Only `--gnm-expressions` needs more of it: `third_party/GNM`, installed with its prediction parts in a Python 3.12 environment of its own, `models/gnm/env` (or set `SCAN3D_GNM_PYTHON`); it fetches its files into `models/gnm/cache` when `GNM_CACHE_DIR` points there.
- **Body under the clothes**: `underbody.py`, with `bake.py` and `skinfill.py` for its skin and `glb.py` to write it as glTF.
- `degrade.py` spoils clean pictures in known ways (light, lens, blur, noise, compression) to test the above against a known truth.

See [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/REDESIGN.md](docs/REDESIGN.md). Each `tests/*_term.py` checks one part on made-up data with known answers, without footage (the `glb`, `hand`, `skinfill` and `underbody` ones need the SMPL-X model; `headfit`, `pose`, `fine`, `moves`, `lids`, `brows`, `gaze`, `eyelook`, `glint`, `lips`, `teeth`, `shade`, `faceskin` and `facepaint` need the FLAME file and nvdiffrast, those of the face also GNM's mesh). `tests/without_card.py` runs any of them on the processor, slowly.

## Test without SMPL-X or videos

```powershell
.\.venv\Scripts\python.exe tests\synthetic.py --blender
```

This builds a stand-in capsule body and renders synthetic observations of it (with clothes and hair enlarging the silhouette) from random poses and views. It then runs the real fit, hair, export and Blender steps and checks that the hidden body shape is recovered.

## Limitations

- Body detail is limited to what SMPL-X can express: no individual muscle definition. Faces are generic SMPL-X faces.
- The segmentation model was trained on selfies. On small, full-body people it is coarse, which mostly affects hair width and fringe detection.
- This is a single camera, so depth is inferred. Long videos of one pose add little; new viewpoints add a lot.

## Licences and consent

- Not included in this repository: third-party code (`third_party/`), model weights (`models/`), the SMPL-X body model and any footage or data of a person (`subjects/`). Get each from its source under its own licence:
  - SMPL-X (smpl-x.is.tue.mpg.de) is for non-commercial research use only.
  - FLAME (flame.is.tue.mpg.de), used by the head fit, is for non-commercial research use only.
  - GNM (github.com/google/GNM), used for the face's mesh and expressions, is Apache-2.0, code and weights.
  - Multi-HMR (github.com/naver/multi-hmr, into `third_party/multi-hmr`) is under NAVER's non-commercial licence.
  - DINOv2 code (github.com/facebookresearch/dinov2, into `third_party/dinov2`) is Apache-2.0.
  - Sapiens 2 weights are under Meta's Sapiens licence, which forbids deepfakes and identification/re-identification uses.
  - DAViD's surface-normal model (github.com/microsoft/DAViD), used by the head step, is MIT.
- nvdiffrast (github.com/NVlabs/nvdiffrast), needed by the head fit and installed separately, is under NVIDIA's source code licence: non-commercial use only.
- Ultralytics YOLO is AGPL-3.0.
- `blender/import_scan.py` runs inside Blender and uses its Python API (`bpy`), which is GPL.
- MediaPipe and OpenCV models are Apache-2.0.
- Building someone's 3D likeness and recognising them across videos is biometric processing. Use it on yourself or people who agreed to it.
