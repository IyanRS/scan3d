# Roadmap

> **Read [REDESIGN.md](REDESIGN.md) first.** Measurements in December 2026 showed the avatar step fails on
> alignment and fusion, not on its settings. The redesign there replaces the avatar plans below.

Goal: video(s) of a person in, a realistic 3D model of that person out, running
locally: first the person as filmed (clothes and hair included), then an
unclothed, hairless body derived from it, ready for clothes and hair in Blender.
The model gets better as more videos are added.

## Done

- **Per-frame camera.** Focal length of every frame from the Sapiens 2 pointmap
  (`camera`), so zoomed shots and wide shots project correctly.
- **Per-frame registration** (`register`): pose, hands, jaw and eyes are refined so
  the body matches Sapiens 2 keypoints, part masks and normals.
  - Lip keypoints open the mouth when the person sings or talks.
  - Outline terms: visible skin must be covered by the body; the body must stay
    inside the person.
  - Frames that still don't match afterwards are left out of everything downstream.
- **Scene step** (`scene`), general, not tied to any object type:
  - *Held objects / occluders*: whatever YOLO-seg includes with the person (or an
    instance touching them) that Sapiens calls background, limited to the person's
    extent (visible outline plus all body keypoints). Treated as "unknown": the
    body may be behind it.
  - *Cross-fades*: a frame that a mix of a frame before and after it explains
    better than either one alone is a blend of two shots, and is dropped.
    The window is in seconds, so any frame rate works.
- **Texture**: skin taken from Sapiens 2 parts, with a band next to hair skipped
  so the hairline doesn't bake into the forehead.
- **Facial expressions per frame**: 50 SMPL-X expression components fitted to
  Sapiens face landmarks (matched by name to SMPL-X's face landmarks), so open
  mouths, brows and lids follow the footage.
- **Shape fit experiment** (`shape`, kept for reference): betas plus a smooth
  displacement shared by all frames, scored on held-out frames. Gains were small
  (held-out missed edge 0.38% -> 0.37%) and pushing the generic template further
  distorts it (neck/jowls). Conclusion: the template is the wrong place to get
  the person's real geometry from.

## Next: reconstruct the person, then derive the body

Change of direction. Instead of deforming a generic body until it matches, build
the person's real (clothed, haired) appearance and geometry from the footage
first, and only then estimate the unclothed body from it.

1. **Gaussian avatar of the clothed person** (own trainer on `gsplat`, Apache-2.0).
   - 2D Gaussians (surfels) in a canonical space, carried into each frame by the
     fitted SMPL-X pose (skinning weights of the nearest body vertex) and the
     per-frame camera. Every shot is just another view of the same canonical person.
   - Initialised from a point cloud: Sapiens depth of each frame, aligned to the
     fitted body (Sapiens depth is relative), back-projected and merged.
   - Losses: colour, person mask, Sapiens normals and depth, plus smoothness.
   - Per-frame colour correction (exposure / white balance) so lighting
     differences between shots aren't baked into the colours.
   - Body pose and expression are refined against the images as well.
2. **Mesh from the avatar**: render depth/normals of the canonical avatar from
   many views and fuse them (TSDF), giving a clothed, haired mesh with texture.
3. **Unclothed body from the mesh**: where skin is visible, the body is the
   mesh; under clothes and hair it is estimated (body fitted inside the clothed
   surface, smooth fill). Hair and clothes can be exported separately.
4. **Later**: per-frame dynamics (muscles, soft tissue), optional upscaling with
   measured and synthesized detail kept apart.

Candidates checked (licence of the code, from GitHub):
- ExAvatar (MIT; needs FLAME and the Inria rasterizer, which is non-commercial),
  GaussianAvatar (MIT), 3DGS-Avatar (MIT), GART (MIT), Vid2Avatar (MIT).
- Animatable Gaussians, GauHuman, 2D Gaussian Splatting: custom/unclear licences.
- `gsplat` (Apache-2.0) renders 3D and 2D Gaussians with depth and normals,
  so the trainer can be written on it without non-commercial dependencies.

### Precision and detail (survey of Gaussian avatar work, December 2026)

On footage filmed in the wild, the biggest gains reported come from refining the
pose of each frame against the images (several dB in published comparisons),
more than from changes to the Gaussians themselves. In order of expected value:

1. **Finger poses**: fit the fingers to hand keypoints from close-up crops
   (`scan3d hands`, registration's hand term). *In progress.*
2. **Earlier joint pose refinement**, held looser at hands and feet, and checked by
   rendering body-part labels against Sapiens' part labels. *In progress.*
3. **Per-part skinning for hands**: discs near the fingers only follow the
   finger they sit on, not an average with the neighbouring fingers.
4. **Appearance per frame**: a colour grid over position and brightness (bilateral
   grid) in place of one colour correction, so stage lighting isn't baked in.
   *In progress.*
5. Per-pixel confidence (down-weight pixels the model keeps failing to explain).
6. Full-resolution patches for faces and hands, instead of the whole crop at
   one resolution.
7. Part-aware densification: lower split thresholds at hands and face.
8. Minimum disc size tied to the pixel footprint (anti-aliasing), so far shots
   don't create needle-thin discs.
9. Perceptual loss (LPIPS, BSD-2) after warm-up. *In progress.*
10. Learned skinning weights, then pose-dependent offsets (wrinkles, muscles).
11. Ordinal depth losses, and keeping the gradients of each loss to the
    parameters it should move.
12. Later: diffusion refinement of unseen areas, TSDF meshing (Open3D, MIT), and
    estimating the body under clothes from the clothed mesh (e.g. ETCH, MIT).

### What the first long runs taught us, and what to try next (December 2026)

**Lesson.** Finer discs (2 mm on hands and face instead of 8–10 mm) made frames
the avatar never saw *worse*, not sharper, and grew opaque clouds 3–6 cm around
the hands. The frames disagree with each other by more than a disc: body pose is
off by 1–2 cm between frames (more on hands), and the stage light changes per
shot. Small discs then fit each training frame on its own. Even on its own
training frames the avatar only reaches ~18 dB, while published single-camera
results reach 27–35 dB (steady light, single-shot HD clips). So the limit is how
each picture is explained (pose, light, outline), not the size of the discs.

**How changes are judged now.** Short test runs side by side (`avatar --tag
--quick --set`, `compare`; see README), at the same step count, with two
controls: the same run with another seed (how much scores move by chance) and the
old coarse discs (does the short run reproduce what the long runs showed). A
ladder of runs on 1, 8 and 64 frames shows how much is lost as frames are added:
if one frame fits well and the score falls as frames join, alignment and light
are the problem, not the representation.

**Ideas to build**, in order of expected value for our failure modes. Each lands
behind a setting so a test run can switch it off.

1. **Discs held to the body surface, with neighbours agreeing.** From ExAvatar
   (MIT code; Gaussians on a subdivided SMPL-X mesh, offsets/scales/colours tied
   to mesh neighbours by a Laplacian; without it they report 34.8 → 28.2 dB and
   floaters). Shape and colour still come from the footage; the body only holds
   the discs in place.
   - Hands: hard limit, discs within 4 mm of the fitted hand (`HAND_SURFACE`). *Built.*
   - Whole body: each disc's distance off the body (along the normal) is kept
     near the local average of its neighbourhood, so a clothed or haired
     "shell" can vary smoothly but single discs can't float off (`SHELL_SLACK`,
     `SHELL_PULL`). *Building.* Later: tie scales and colours to neighbours too.
2. **Confidence per pixel.** Pixels the avatar keeps failing to explain
   (misaligned edges, motion blur, a held object) are down-weighted instead of
   dragging geometry around. Idea from EVA (no licence stated: idea only); ours
   is a robust weight on the colour error (`ROBUST`). *Built, testing.*
3. **A stricter colour model.** Free per-frame colour grids can also soak up
   misalignment and don't carry over to unseen frames. Replace with per-frame
   exposure and white balance (PPISP, Apache-2.0, also models the camera's
   response curve and vignetting) plus one shared surface colour lit by a
   low-order per-shot light from the avatar's normals (see "Colour without the
   light"). First test: grids off (`GRID_LR=0`). Second: the light model of
   `scan3d/light.py` in training (`LIGHT=1`): disc colours in linear light,
   27 light numbers per frame on Sapiens' normals, overexposed channels left out,
   and the overall tint set afterwards from skin colour and any white garment.
   *Built, testing.*
4. **Sapiens normals shape the surface.** Full-resolution normals of the face
   and hand close-ups (`CLOSE_MAPS`, *built*), and each loss moving only the
   parameters it should: normals turn discs, ordinal depth moves them (FMGS-Avatar,
   idea only). Normal integration into per-frame depth (as in ECON's BiNI) is an
   option to reimplement from the paper (its code is GPL-3.0).
5. **Per-frame leftovers.** Small per-frame corrections that absorb what pose
   and light can't (WildGHand, idea only), or pose-dependent offsets (wrinkles,
   muscles; item 10 above), so the shared avatar isn't pulled toward each frame.
6. **Joint camera and body refinement** across shots (JOintGS: MIT code,
   non-commercial checkpoints, ideas usable).
7. **Generative priors only for what was never filmed** (back, sides): reported
   to fill shape plausibly, not to add real detail; the usable ones need
   non-commercial weights or 40 GB of GPU memory. Later, optional.

Also built for the same failure modes, behind settings:

- **Per-frame warp** (`WARP`): 400 control points on the body, each frame may move
  them a little (held small and smooth), for what the fitted pose gets wrong.
- **Held-out frames get their pose fitted before scoring** (`EVAL_POSE_STEPS`, 40
  steps against the image, outline, normals and depth, discs fixed), as is usual
  in published scoring. Without it, an unseen frame is scored at a pose the avatar
  never trained with, and the pose error swamps everything else.
- **Body-surface fill** (`FILL`): rest-pose discs where the depth maps left gaps.
  On this footage it adds only 873 discs, so depth already covers nearly all.
- **Light solved, not trained**: each training frame's 27 light numbers are found
  by least squares every time the frame is shown (damped toward even light).

**A trap found on the way.** Per-frame values (colour corrections, pose changes,
the warp) are one tensor each with one Adam optimizer. Adam keeps moving every
row on its momentum, so frames not being shown drift: the warp reached 28 mm
after 300 steps. The warp now has its own optimizer that only touches the row of
the frame shown; `FRAME_ROWS=1` does the same for colour corrections and poses.

Realistic target from footage like this, by the literature: a clean body and
face with plausible hands; nobody has shown detailed fingers from old multi-shot
footage under coloured stage light.

### Speed (measured December 2026)

`PROFILE=1` times each part of a training step. At 686k discs on the RTX 3060 Ti
a step took ~320 ms, of which ~240 ms was the backward pass. Taken apart, most of
it was carrying the discs along with the body, done twice per step (frame and
close-up): ~144 ms forward+backward each time. In it were:

- batched 3x3 matrix products, sent to a general matrix-multiply kernel made for
  large matrices (about half);
- the quaternion conversions picking single elements, each with its own backward;
- an SVD of every vertex's rotation.

Written as plain element-wise arithmetic (the rotations composed as quaternions,
the nearest rotation by Newton's polar iteration), with the blend as a sparse
matrix, it takes 27 ms. That is the same maths: results agree to float rounding.
The discs are placed once per step and reused for the close-up.

Drawing is cheap by comparison: ~25-30 ms with 14 part channels, which the 2DGS
rasterizer pads from 18 to 32 (it only takes powers of two). Drawing them
separately measured slower, so they stay together.

Further options, from a survey of fast Gaussian training (measured on other setups
unless said). Nothing here changes results until tested:

- **Fewer steps.** Published avatar trainers use 1-15k steps (3DGS-Avatar 15k;
  Turbo-GS 10k on scenes). Score one long run at 10k/15k/20k/30k on the same
  held-out frames and stop where it levels off.
- **Fewer discs.** Time grows with disc count. Taming 3DGS reports 5-10x fewer
  Gaussians at about the same PSNR, but LPIPS 0.02-0.04 worse. Avatar methods
  that train in minutes use 10-50k (GauHuman, GART, EfficientHuman), though
  without face and hand close-ups. Test a lower cap against close-up LPIPS.
- **Held-out pose fitting** was 458 of 479 s of scoring; it should gain the same
  from the faster carrying. It could also start from the neighbouring frame's
  result and stop early.
- **Cheaper LPIPS**: half precision for its VGG, or every few steps.
- Small: no host syncs per step (`float(tensor)` for the log), fused SSIM
  (MIT), frames kept as 8-bit on the GPU (memory, not time).
- Not for us: sparse/visible-only Adam (nearly every disc is in view in a
  full-body frame), second-order optimizers (3DGS-LM needs ~53 GB).

### Where we stand, and what closes the gap (literature, December 2026)

Primary sources only; numbers are the papers' own tables unless marked.
- **Our scores are less far behind than they look.** Published avatar PSNR is
  mostly computed on the whole image with the background, which adds
  10·log10(1/share of person pixels): 5-8 dB when the person fills 15-30% of the
  frame (ExAvatar on NeuMan: 27.5 dB with background, 34.8 on the person alone).
  The closest benchmark to our footage, WildAvatar (YouTube clips, split at every
  cut), has the best per-subject methods at 23-26 dB whole-image, roughly
  20-22 dB on the person: we (17-18) are some 2-4 dB behind, not 10-15. No
  published method handles cuts, zooms and shot-wise stage light together.
- **The outline points at alignment**: our outline IoU is 0.75-0.82, ExAvatar
  reports 0.96. In every paper that measures it, refining pose (and camera) by
  the photometric loss gains most where the starting poses are worst
  (+2.6 to +4.1 dB in GaussianAvatar, +2.7 in HumanSplatHMR, +2.3 dB on hands in
  EVA; +0.14 on lab data with good poses).
- **The footage may cap detail**: old broadcasts are often upscaled from standard
  definition, i.e. about a third of their pixels' worth of real detail, which limits ears and fingers whatever the method.

Next, in order (each judged by the quick runs):
1. **Wider pose and camera refinement**: every SMPL-X parameter including
   fingers, jaw and a per-frame focal/scale (no paper refines focal; zooms need
   it); appearance first, then joint refinement; per-person joint offsets
   (ExAvatar, MIT); a longer held-out fit. The 1/8/64-frame ladder says how much
   is alignment.
2. **Anti-aliasing**: gsplat's 2D discs have none, and we train on full-resolution
   close-ups but score other shots at 512x384 (the 2 mm discs that scored worse).
   Test first (`_work/alias_test.py`: held-out frames drawn at 2x and averaged
   down, same fitted poses); if it helps, give each disc a minimum size from the
   finest view that sees it and a screen-space filter (Mip-Splatting's idea; its
   code is under the Inria licence).
3. **Discs bound to triangles** of a subdivided SMPL-X in the face, hands and
   ears (ExAvatar's Laplacian-regularised offsets: 34.8 vs 28.2 dB without), and
   **densification thresholds per body part** (EVA: +1.0 dB hands, +0.5 face).
4. Smaller: low-dimensional appearance codes per disc and frame (WildGaussians'
   idea; gsplat has `app_opt`); a small pose-conditioned non-rigid residual
   (carries over to held-out frames, unlike the per-frame warp); weighting frames
   by sharpness instead of modelling motion blur.
   Per-part growth is ready to test (`GROW_HANDS`, `GROW_HEAD`: hand and head
   discs grow at a lower gradient threshold).
   Alignment, from the first ladder runs: 64 training frames scored better on
   held-out frames than all 409 (outline 0.869 against 0.818; a second seed moves
   it by 0.01). In 4000 steps each of the 409 frames is shown about 10 times, and
   its pose moves at Adam's 3e-4. Held-out frames get 40 steps at 2e-3 before
   scoring, so the frames the avatar learns from are likely aligned worse than
   the frames it's judged on. Ready to test: `POSE_LR`, and `POSE_PASS` (once
   during training, every training pose is fitted with the avatar fixed).
   The quick test chain (4000 steps each, 115 held-out frames; a second seed
   moves the outline by 0.01 and PSNR by under 0.1 dB):
   - Colour without the light (`LIGHT=1`) is the one clear win: +1.0 dB on the
     person and on the hands, +0.9 dB on hand close-ups, LPIPS 0.290 to 0.249,
     and the stage tint is gone from the turntable (white clothes, even skin).
   - Keeping hand discs on the hand surface works (79% of hand discs over 1 cm
     off the hand, to 0%; hand close-up surface error 40 to 37 degrees), with
     no change in PSNR.
   - The surface shell keeps discs near their neighbours (69% to 3%), but the
     upper arms turn into hollow rings: not adopted as it stands.
   - Per-frame warp, the per-frame colour grid, edge fill, robust loss,
     per-frame rows and a coarser split: no change beyond noise.
   - The balloon-shaped upper arms are in every run; the arms move most, so
     they are where pose errors would spread discs out, which points back to
     alignment.

### The body under the clothes (built December 2026: `scan3d/underbody.py`)

After Zhang et al. 2017 (BUFF; 2.4-2.6 mm on minimally clothed ground truth),
which needs exactly what we have: skin/clothing labels and a fitted SMPL-X.
1. **What each disc was seen as**: every training frame is drawn with blank
   per-disc label colours against Sapiens' labels; the gradient gives each disc
   its share of every label, weighted by how much it showed. The same pass
   records which side of each disc the cameras saw: its outside. (Geometric
   guesses of "outside" were wrong for 6-19% of discs near ears, the face and
   toes: thin parts, short bones.)
2. **The body, in the rest pose**: seen skin attracts the surface (robust,
   point-to-plane); every disc keeps its nearest body vertex on its inner side by
   a margin per label (tight top 2 mm, trousers 4, shoes 5, hair 3); clothing pulls
   weakly toward a typical gap, with a pull that stops growing (loose cloth
   doesn't drag the body out); hair only bounds. The shape is fitted first with no
   offsets (the registration's were fitted to the clothes), then held while
   smooth, small offsets (Laplacian, magnitude, left-right symmetry where skin
   wasn't seen) take what the shape can't reach.
3. **Checks**: `tests/underbody_term.py` dresses a known body (top 4 mm, trousers
   15, shoes 8, hair 16 on average) and recovers it to 0.9 / 4.6 / 2.6 / 4.1 mm,
   seen skin to 1.0 mm. On real data, `--check l_farm,r_farm` takes the forearms'
   seen skin as tight clothing and reports how far the estimate lands from it
   (2.7 mm on the test case).
4. **Next**: the head under hair from a head prior fitted to face, ears and neck
   (FLAME 2023 Open is CC-BY-4.0; the other FLAME versions and the SMPL-X shape
   space are non-commercial); then detail as a scalar displacement along the
   normal on a once-subdivided mesh, only on confident skin, baked to a UV map;
   for loose trousers, the body's outline kept inside the clothing mask in every
   frame. Learned alternatives (ETCH, ETCH-X, PTF, IPNet) have non-commercial
   weights or training data.

### A mesh for Blender (research, December 2026)

No extractor recovers detail the discs don't hold, and the better ones (GOF,
RaDe-GS, PGSR, MILo, SuGaR) are training methods with their own rasterizers,
all under non-commercial licences. The recommended route:
1. **High-resolution reference mesh** from our own TSDF: median depth, 1 mm
   voxels in a narrow band around the current mesh (0.5 mm for the head and hands,
   from close-up cameras), truncation of 2-3 voxels (our 12 mm/3 mm loses ear rims),
   samples weighted by view angle, marching cubes; screened Poisson (MIT) as the
   fallback. A 1 mm band fits in ~0.2 GB.
2. **Clean template**: SMPL-X subdivided (about 42k vertices at level 1, 167k
   at level 2) with offsets mostly along the normal, fitted to that mesh; its own
   UVs and skinning weights come along (ECON also keeps SMPL-X hands).
3. **Bake**: displacement (EXR) and tangent-space normal maps (MikkTSpace, as
   Blender and glTF use); colour by short rays through the discs along each
   texel's normal, composited (nerfstudio's exporter, Apache-2.0, does this),
   which avoids the blur and seams of blending views. A 2k map already holds what
   ~700k discs carry.
4. **Export** glTF 2.0 with a skin (pygltflib, MIT; trimesh can't write skins),
   expressions as morph targets, the displacement map alongside. Blender itself
   only as a separate program (scripts that import bpy must be GPL).
Licences: SMPL-X's covers its meshes and weights (non-commercial); nvdiffrast is
non-commercial; PyMeshLab is GPL.

Built: `scan3d/bake.py` bakes maps onto the body's UV layout by short rays
along the normal. Each ray evaluates the discs exactly as the renderer does and
composites them front to back. Outputs: colour, coverage, displacement (16-bit,
±10 mm) and an object-space normal. `--skin-only` keeps only the discs labelled
skin. It writes a textured `.glb` as well. `tests/bake_term.py` uses a 2 mm bump
painted with a known pattern and a strip with no discs: colour error 0.003,
displacement error under 0.01 mm, normal error 0.12°, no coverage over the
strip. `scan3d/skinfill.py` fills the skin that was never filmed:
- Overall colour: interpolated harmonically over the mesh, so it crosses UV
  seams.
- Fine detail: random overlapping patches of seen skin, taken away from the face.

On a synthetic skin where only the forearms, hands and head are seen
(`tests/skinfill_term.py`), the seen skin is kept exactly. The guessed tone is
20% closer to the truth than a flat average, and the detail matches the seen
skin's strength. Still to do: tangent-space normal maps (MikkTSpace) for posed
use; a skin-hue prior and a learned skin model for better fill.

Built so far: `scan3d/glb.py` writes binary glTF from scratch (no library):
mesh, skeleton, 8 joints per vertex, expressions as shape keys.
`tests/glb_term.py` re-poses the body from the file alone and matches the
body model's skinning to 0.01 mm (4 joints per vertex: 4.6 mm at worst).
Blender 5.3 imports it with 55 bones and the shape keys, and the rest pose
agrees to 0.0001 mm. The body fit writes `underbody/body.glb`. The body
model's pose corrections (median 1.7 mm, up to 17 mm at bent joints) can't be
stored in glTF; corrective shape keys driven by bone angles inside Blender
would be the way, as a separate GPL script.

### Colour without the light

Goal: each surface's own colour as it would look in daylight, with the light of each
shot taken out. Planned after the 600-frame comparison:

1. **Light per frame on the surface normals**: a few numbers per frame (spherical
   harmonics, 9 per colour channel), applied at Sapiens' normal for each pixel (the
   avatar's own normals where Sapiens has none). The avatar's colours are what's left.
   Work in linear light, not in the video's gamma-encoded values, so light and colour
   multiply. Each channel counts in proportion to the light it received; overexposed
   pixels and shine (moving highlights) are left out.
2. **Overall tint from a white reference**: the brightest, least-coloured surface on
   the person (a white shirt, say) is taken to be white. It needs no single frame where
   it looks white: it has one colour all video long, and in each frame it shares the
   light with the skin.
3. **Overall tint from skin colour**: the average skin colour over the body has to land
   where real people's skin lands in daylight. Applied to the average, never to each
   spot, so lips, flushed cheeks, veins, tattoos and makeup keep their colour.
4. The two tint estimates are combined by how sure each one is; if they disagree the
   tool says so, and an optional setting names the region that is white.
5. Check: a held-out frame should be reproducible by fitting only its light.

The pieces are in `scan3d/light.py` (not yet used by the avatar), checked by
`tests/light_term.py` on synthetic bodies under coloured lights, with 8-bit clipped
video and 10-degree normal errors. Light on the normals: 0.10 vs 0.15 colour error per
spot (log colour ratios) for one gain per frame. Overall tint, skin and white top end up
within about 0.1 of their daylight colour with a white reference, under a lamp, a purple
stage light or a green cast, for light, medium and dark skin. With skin alone the
green-magenta error stays under 0.02, while warm-cool can stay off by up to 0.75 under
a lamp, as expected. A bluish "white" (optical brighteners) costs about 0.05.

What real skin colour covers (International Skin Spectra Archive, Lu et al.,
Scientific Data 2025, doi:10.1038/s41597-025-04857-5; 15,256 spectrometer readings of
2,107 people in eight groups, D65). Only these derived numbers are used; the dataset
itself is not in this repository (its record lists no licence).

- In log colour ratios (ln R/G, ln B/G, linear sRGB): mean (0.527, -0.401); main
  axis (-0.584, 0.812), which runs warm to cool; cross axis (0.812, 0.584), green to
  magenta.
- One person's average skin, 1st to 99th percentile: -0.29 to +0.20 along the main
  axis, -0.12 to +0.18 across. Darker skin sits toward the warm end (down to -0.54 in
  the African group, which the authors say is under-represented, so the band gets a
  margin there). Body locations within one person differ by about 0.07-0.09 (sd).
- Shift caused by light, with the camera balanced for daylight: 2500 K -1.96,
  3500 K -0.97, 4000 K -0.69, 5000 K -0.32, 10000 K +0.37 (all along the main axis);
  a purple stage light about +1.4 across, a mild green cast -0.3 across.
- So the skin prior pins green-magenta tints tightly and rules out light warmer than
  about 4000 K or cooler than about 10000 K; between those, warmer light and darker
  skin look alike, and the white reference decides.

### Hair, as a separate pass (first version built)

**Built** (`scan3d/face/groom.py`, stage `hair`): where hair grows, how high it lies, its
direction, waviness, colour and lightness are measured on the close-ups and grown as strands;
eyebrows, moustache and beard are found in the skin map, which gets plain skin instead.
What no photo shows is carried on from beside it. Stubble stays paint. Not yet: lashes,
body hair, curls, `groom.json`, export. The plan below is the full version.

Goal: a deterministic description of every hair region (scalp, eyebrows, lashes,
moustache and beard, body hair) that Blender can rebuild, measured from the footage
where the footage shows it and taken from stated priors where it doesn't. It comes
after the mesh (outer surface of the hair), the body pass (skull and skin under
the hair) and the colour module (colours without the light), and uses all three.

**What exists to describe hair.** There is no standard for describing a groom as
parameters. Every grooming tool (Blender, XGen, Houdini, Ornatrix) has its own, built
from the same parts: guide strands for the overall shape; maps over the skin for
density, length and direction; and procedural modifiers (clump, curl, frizz). The
exchange standard is the strands themselves as curves. Alembic is one form, often
with the `groom_*` attribute naming Unreal reads (width, colour, guide, group id).
USD basis curves are the other. Blender 4 imports both as hair curves. Hair colour
in Blender's Principled Hair BSDF is pigment, not a colour: melanin amount and
melanin redness (the share of pheomelanin). So it is free of the light by design.

**The description**: `hair/groom.json`, plus maps on the body's UV layout. For
each region:
- **Amount and size**: density (hairs per cm²), coverage, length.
- **Direction**: growth direction (a tangent field on the skin) and lift (angle
  from the skin).
- **Curl**: curve diameter, number of waves, and helical vs planar. These are the
  measures De la Mettrie et al. (2007) took from 2,449 people in 22 countries and
  sorted into eight types. Lasisi et al. (2021) measure median curvature. Curl
  maps onto Blender's curl node (radius, frequency) plus frizz.
- **Clumping**: size and amount.
- **Fibre**: thickness and cross-section aspect ratio (Blender's Huang hair model
  takes the latter).
- **Colour**: melanin, redness, grey share, change from root to tip, shine.

Scalp hair also gets guide strands, because a hairstyle is a shape, not a map.
Every value records whether it was measured or is a prior.

**Measuring it.**
- **Regions**: Sapiens labels scalp hair. Facial and body hair are found on the
  skin's own colours (light removed): fine oriented texture, plus colour away from
  the person's skin tone.
- **Direction**: per-frame 2D orientation maps from a bank of oriented (Gabor)
  filters, the standard recipe since Paris et al. (2004). Close-ups are used
  first. The maps are lifted onto the 3D surface with the known cameras and
  combined over frames, giving a line field. Which way is root to tip comes from
  the roots on the skin and from continuity.
- **Shape and length of scalp hair**: the hair volume is the space between the
  skull and the mesh's outer surface. Guide strands are traced from the scalp
  through the volume along the line field; the length is where they leave it.
- **Curl**: from close-ups, the wavelength and amplitude of the wave pattern
  along the flow. Whether the curl is helical or planar comes from how the
  pattern changes with view angle.
- **Colour**: the de-lit hair colour gives absorption, by inverting the hair
  scattering model (Chiang et al. 2016 give the mapping). Absorption gives
  eumelanin and pheomelanin amounts, which become Blender's Melanin and Melanin
  Redness.
- **Density**: the least observable. Coverage (how much skin shows through),
  together with length and fibre thickness, gives an estimate; otherwise a
  typical value for the region is used.
- **What video can't show**: a single hair is 0.05-0.1 mm, below a pixel even in
  close-ups. Fibre thickness and cross-section therefore come from priors keyed
  to the curl type.

**Rebuilding and checking.** The Blender script builds a hair curves object per
region:
- guides, interpolated to the measured density;
- clump, curl and frizz nodes driven by the maps;
- the Principled Hair BSDF with the measured pigments.

The groom is then rendered (Blender, headless) from the frames' cameras under
each frame's fitted light. It is compared with the footage on hair outline,
orientation (angle error) and colour, the same loop the avatar uses.

**Ready-made tools** (licences read from GitHub, December 2026). Strand
reconstruction from a single video exists, but none of it can be shipped:
- GaussianHaircut: CC BY-NC-SA.
- MonoHair, Neural Haircut, HairStep, HAAR and CT2Hair: CC BY-NC.
- DiffLocks: non-commercial research only.
- Perm, a parametric hair model with guide and detail textures on the scalp
  layout: MIT code, but it includes NVIDIA-proprietary code, and its authors say
  tightly curled hair isn't reconstructed well yet.
- Facial hair: strand capture exists only for multi-camera studio setups.

So the pass is our own code. One of these tools may be run privately as a
comparison, never shipped.

### Skin material, after colour (planned)

Goal: what Blender's Principled BSDF needs for skin, each value marked as measured
from the footage or assumed. Nothing here exists yet: the avatar keeps one colour per
disc, and Sapiens 2 has no material model (pose, parts, normals, pointmaps, matting).

- **Base colour**: the colour pass above.
- **Metallic**: 0. Skin, hair and fabric are not metals; only jewellery would differ,
  and that belongs to the clothes.
- **Normal map**: baked from the avatar's geometry onto the exported mesh, as fine as
  the footage allows (wrinkles and folds in close-ups). Pores (0.05-0.3 mm) are far
  below the best ~1 mm per pixel of ordinary video, so fine skin texture is a detail
  map whose strength per region is assumed.
- **Roughness and specular strength**: from highlights. Needs sharp normals, a light
  model with a few sharp lights per frame (the colour pass's smooth per-frame light
  makes no highlights) and a microfacet (GGX) lobe in the renderer. Fitted as a few
  values per region (forehead, nose, cheeks, lips, scalp, arms...) smoothed into a
  map, not per pixel. What is measured is the skin as filmed (sweat, oil, makeup),
  so it is reported as such. Modelling shine also keeps it out of the base colour,
  where it now shows as lighter patches on foreheads and noses.
- **Subsurface scattering** (weight, radius, scale): the largest part of how skin
  looks, and not measurable from ordinary video. Assumed from published skin values,
  scaled by the measured skin colour (more melanin, less red spread).
- **Sheen** (fine body hair) and **coat** (a sweat film): assumed, or coat from
  highlights where they are sharp.

Check: render the exported material in Blender under each held-out frame's fitted
lights and compare with the footage.

Tools looked at (December 2026):
- IntrinsicAvatar (CVPR 2024, MIT): albedo, roughness and metallic of a clothed
  person from one video, by ray tracing; the closest match. Its dependencies'
  licences are still to check.
- Marigold-IID Appearance (code Apache-2.0, weights OpenRAIL++): albedo, roughness
  and metallic from one image; trained on indoor scenes, so skin is outside what it
  learned. At most a per-frame hint.
- Face-only: FLARE (non-commercial), RGB↔X (Adobe research licence), the intrinsic
  decomposition of Careaga and Aksoy (academic use only), NextFace (GPL-3.0, which
  would make the whole tool GPL if combined).

Licences to keep in mind: Multi-HMR (NAVER terms), Sapiens 2 (custom licence that
forbids, among other things, identification and biometric processing) and SMPL-X
(non-commercial) are downloaded by users themselves and never shipped. Hand
models with MANO-only weights (HaMeR, WiLoR) are avoided for the same reason.

## Principles

- Everything runs locally.
- No fixes specific to one video or one kind of object; every rule must hold for
  any footage. Thresholds tuned on one sample are noted and re-checked on others.
- Third-party code, model weights, body-model files and any footage or data of a
  real person stay out of the repository. Users download them under their own
  licences (see README).
