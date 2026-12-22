# Why the avatar is poor, and the redesign

The avatar step produces blurred colour, blobs and a swollen shape. Tuning its
settings moves the scores by fractions of a decibel. This note records what was
measured on the test footage, what causes the result, what the literature does
about each cause, and the design that replaces the current one.

## What was measured

Test footage: 1440x1080, 60 fps, 600 sampled frames, 524 kept after
registration. Scripts: `size_check.py`, `diag_pixels.py`, `diag_reg.py`,
`diag_detail.py` (kept with the subject's working files).

| Question | Result |
|---|---|
| How far is the registered body from the keypoints it was fitted to? | Wrists: 2-4 cm median, 5-11 cm in a quarter of the frames, over 15 cm in a tenth. Shoulders 3-4 cm. |
| How well does the head line up? | Face landmarks are 3-4 mm off (5-12 video pixels in a close-up). The best 2D shift, turn and scale doesn't reduce it: the face shape itself is wrong, not only its pose. |
| Where do the discs end up? | 42% of torso discs sit more than 4 cm outside the body, 85% of them on the side facing the camera. Arms: 17-39%, all around. With 64 frames instead of 409 these fall to 23% and 5-11%. |
| Are neighbouring video frames used? | No. Sampled frames are 1.5 s apart (median); none are neighbours. Every pose is estimated from one picture. |
| Does letting training move the poses faster help? | No: outline match fell from 0.82 to 0.77. |
| How much detail do the best face frames hold? | Faces up to 632 px wide; 340 frames have a face of 150 px or more. The sharpest hold about 300-345 px of real detail across the face (the remaster is an upscale). |
| How much of it does training see? | The training picture is the person crop at 0.38 scale. No face is ever seen larger than 176 px. |
| Do frames differ in quality? | Among 47 large faces, sharpness at a common size varies from 21 to 2225; a quarter are blurred. Real detail varies from 110 to 345 px for the same nominal size. |
| Are the best frames used? | Registration drops 45% of the frames with the largest faces (20 of 44), against 4% of wide shots. |
| Is the fitted body itself too heavy? | No: 75 kg at 1.77 m. The bulk is discs. |

## Causes, in order of damage

1. **Alignment is off by centimetres, and nothing in the method can fix it.**
   Detail survives only if every frame agrees on which point of the surface a
   pixel shows. That needs about 1 mm on the face and a few millimetres on the
   body. We have 3-4 mm on the face and centimetres on the limbs. The reasons:
   - Each pose comes from a single picture, where depth is ambiguous. The
     video's strongest cue, that the next frame is almost the same, is unused.
   - The head is a generic face with 16 shape numbers. It can't take this
     person's face, so even a perfect pose leaves millimetres of error.
   - Refining poses against the avatar during training is circular: the avatar
     is blurred because the poses are off, and a blurred avatar can't locate a
     pose precisely.
2. **Every frame gets an equal say.** A sharp close-up and a blurred one pull on
   the same discs with the same weight. The average of imperfectly aligned
   pictures is blur, however many discs there are. Nothing measures sharpness,
   and the registration step discards close-ups more often than wide shots.
3. **Discs float freely and multiply.** Under alignment noise, free discs with
   growth explain each frame by spreading out, and nothing ties them to a
   surface. That is the blobs, the balloon arms and the belly drifting towards
   the camera.
4. **Resolution is capped before training starts.** The best frames lose about
   half their real resolution, and colour is stored per disc at about 2.5 mm
   spacing where the footage resolves about 0.45 mm.
5. **Stage light is baked in.** Removing it is worth 1 dB (already built).

The earlier mesh-based attempt and the current disc-based one failed for the
same two reasons (1 and 2). The representation was changed twice; alignment and
fusion were not.

## What the literature does about each

- **Alignment.** Every strong per-subject method works on a continuous clip and
  refines poses with the model: worth 2-3 dB in four published ablations
  (GaussianAvatar, EVA, GaussianAvatars, FlexiAvatar). They start from a far
  better fit than ours. Fitting a body to optical flow or point tracks across
  a clip (Alldieck 2017, BANMo, Shape of Motion, MoSca) is what makes a
  single-camera fit well constrained. A camera cut is a free second view of the
  same pose (Pavlakos 2022).
- **Faces from uncontrolled pictures.** Photo-collection work reconstructed
  detailed faces of public figures from unposed pictures: estimate pose from
  landmarks, warp to a template, and for each surface point keep only the
  pictures that fit there (Kemelmacher-Shlizerman and Seitz 2011, Suwajanakorn
  2014/2015). They state that a plain mean wipes away the details.
- **Fusion.** Multi-view texturing picks one source picture per face of the
  mesh and levels the seams (Waechter 2014), so sharpness equals the best view.
  Blending needs alignment to about a texel; selection tolerates a few;
  super-resolution needs sub-pixel (Goldluecke 2014). Per-frame scalar weights
  are the weak form and can hurt; per-texel selection is the strong one.
- **Representation.** Discs fixed to the surface, with no growth and offsets
  along the normal only (ExAvatar, GaussianAvatars, FMGS-Avatar, HAHA).
  ExAvatar loses 6.6 dB without its surface regulariser.
- **Fine geometry.** Integrate predicted normals against the fitted surface
  (ECON, SuperNormal).

No published system does point-track bundle adjustment of a body model across
broadcast shots, or rebuilds the head across shots and stitches it to a body.
The parts exist; the assembly is ours.

## The redesign

Principle: get the alignment right first, per part and per shot, at full
resolution. Make the surface the unknown, not a cloud. Choose observations, do
not average them.

1. **Shots, not frames.** Keep continuous clips. Score every shot per body
   part: pixels per centimetre, sharpness inside the part's mask, motion,
   lighting, how much is hidden. The scores drive everything after.
2. **Track inside each shot.** Dense keypoints on part crops at full
   resolution (the face on a face crop, not on the whole person), plus point
   tracks through the clip. Solve the clip together: smooth pose over time, one
   shape, one focal length per shot (or a smooth zoom).
3. **The head first, as a near-rigid object.** Its own free-form shape, a pose
   per frame, jaw and expression, solved over all close-up shots by bundle
   adjustment on landmarks and tracks. Target: landmark error under 1 mm.
4. **A surface, not a cloud.** A mesh with displacement and UV textures. For
   rendering, discs fixed to its faces: no growth, movement along the normal
   only. The surface is solved from the footage; the body model only says how
   the parts move.
5. **Selection, not averaging.** For each texel, rank the observations by pixel
   density, sharpness, facing angle and fit. Blend the coarse colour broadly and
   take the fine detail from the best few. Train and score at native
   resolution on crops.
6. **Fine geometry from normals.** Predict normals on part crops, fuse them in
   UV with the same ranking, integrate into displacement.
7. **Keep:** colour without the light, the unseen-skin fill, the body under the
   clothes, the bake and the Blender export.

## Order of work, each with a pass mark

| Step | What | Pass mark |
|---|---|---|
| 1 | Head from close-ups: dense face landmarks on full-resolution face crops, free-form head shape, bundle adjustment over the sharpest shots | Landmark error under 1 mm (now 3-4 mm) |
| 2 | Face texture by selection from those frames | The texture is as sharp as the best frame; the mean of the aligned frames is visibly sharp |
| 3 | Discs fixed to the surface, for the head | No disc further than the allowed offset; held-out face close-ups well above today's 17 dB |
| 4 | Per-shot body tracking with point tracks | Wrist error under 1 cm at the median, no long tail |
| 5 | Normals into displacement | Nose, ears and lips have edges in a side view |
| 6 | The same for hands, then the whole body | Blob measurement near zero; outline match over 0.9 |

Steps 1 and 2 need no new downloads and little GPU time, and they test the two
main claims on the part of the body with the most detail.

## Building blocks to check before adopting

Licences as reported by a review in December 2026; each is verified again
before anything is downloaded.

| Need | Candidate | Licence reported |
|---|---|---|
| Body pose and shape per frame | SAM 3D Body | Custom, commercial use allowed |
| Body model for a public release | MHR | Apache-2.0 |
| Point tracks in a shot | TAPNext / BootsTAPIR, AllTracker | Apache-2.0, MIT |
| Frame-to-frame flow | SEA-RAFT | BSD-3 (weights unstated) |
| Matching between shots | RoMa | MIT |
| Human normals | DAViD | MIT |
| Head model and fitter | GNM | Apache-2.0 |
| Mesh rasteriser | DRTK, PyTorch3D | MIT, BSD-3 |
| Texturing reference | mvs-texturing | BSD-3 |

Used now and not suitable for a public release: Multi-HMR and SMPL-X
(non-commercial). Sapiens 2 has a custom licence with limits on use.

## Head prototype: what was found (`scan3d/head.py`)

Run as `python -m scan3d.head SUBJECT [frames landmarks masks solve mesh normals fuse texture pictures]`.

What held up:

- **Landmarks at full resolution, solved over all close-ups.** 243 landmarks per frame from tight head
  crops; one head shape, a pose per frame and 12 movement patterns for expression. Fit: 0.67 mm on solved
  frames, 0.75 mm on held-out frames (the old registration: 3-4 mm). The camera must be written as image
  scale plus perspective; with focal length and distance the two trade off and the fit is worse.
- **Expression is large and has to be modelled.** Lips move 7 mm at the median frame and 23 mm in the top
  tenth, the jaw 12 and 34 mm; nose, eyes and ears stay within the 1.5-2.3 mm noise floor.
- **A single frame holds dense shape, if the normal model is good.** Sapiens 2 (0.4B) normals on a wide
  head crop are soft. DAViD's normal model (MIT) on a crop where the face fills the input shows teeth,
  lips, nostrils, eyelid creases and ear folds. Cropping tighter than the face, or tiling, breaks it: the
  model needs to see the whole face.
- **Depth from normals alone is a flattened relief**, 2-4 times too shallow (steep parts hold most of
  the depth and are under-read). Overall depth has to come from the landmark mesh; normals add the shape
  finer than about 15 mm.
- **Fusing the frames' depth maps in a volume** (each frame brought to the head at rest through its
  pose and expression) gives a coherent head with no generic head bent into shape. Frames lie 1.2 mm
  from the fused surface at the median.

What did not:

- Averaging normals from all frames onto the coarse mesh (flattened the nose, tore the eyes).
- Pushing each frame's depth onto the generic mesh along its normals (tears wherever the generic
  features sit a little to the side of the real ones).
- Lining frames up with each other by optical flow on the texture map (followed noise).
- Choosing texture sources by sharpness alone (picks highlights and creases of expressions).

Open:

- The fused surface is a consensus of some 270 frames and is softer than any single good frame. Detail
  should be added by selection: the few frames that see each part best, measured against the fused
  surface.
- The texture has to be rebuilt on the fused surface (so far: a median colour per vertex).
- Hair is fused as a surface; the scalp under it is not known.

### Skull and jaw (`head jaw` step)

The head re-solved as two rigid parts plus a little soft movement: the skull carries the pose (nose and
ear landmarks may not move on it), the jaw turns on a joint (hinge angle kept between closed and 40
degrees, small sideways turn and slide), each skin point follows the jaw by a share between 0 and 1, and
six free patterns take what is left (brows, lids, lip shapes).

- Landmarks on held-out frames: 0.49 mm, against 0.73 mm for the first solve with 12 free patterns.
- The solved jaw angle was checked against something the fit never saw: the gap between the upper and
  lower teeth in the segmentation (83 frames). Correlation 0.88.
- Things that went wrong on the way and are worth remembering: fitting only the steadiest landmarks left
  the lips out of most frames (the jaw then barely opened while the fit looked excellent); a squashed
  parametrisation of the hinge angle gave gradients too small to move; a free pivot or free shares
  wander off (the joint ended metres away) and have to be held near the body model's.
- In the fusion it changed little so far: depth maps lie 1.16 mm from the fused surface (1.17 mm before),
  with 316 frames usable instead of 276. Ears came out cleaner; the mouth did not (a hole under the lower
  lip, mouth interior fused onto the lips). The share of the jaw is carried on a 4 mm grid, too coarse
  for the line between the lips.
- Not done: no bone surface is reconstructed (it is motion only), the joint position is the generic
  head's, and the teeth are used as a check, not as measurements.

## Strict benchmark: synthetic truth first, the real footage as the final judge

Where things stand, judged strictly: side by side with real close-ups the model is not close. The cheekbones, jaw
line and lips are the wrong shape. The eyes are slits with no lid thickness or wet line. The ears are blobs. The skin
reads as smooth wax with no pores or fine wrinkles, and the moustache and brows are smudges with no hair structure.
Scores that improved from one run to the next hid this, because each run was compared with the run before it, not
with the footage. From here on, every result is compared with the footage and with a known truth.

**Two pass marks, both absolute.**
1. *Synthetic, against a known truth.* The truth is a head scan that our pipeline did not make: a real
   photogrammetry head with its own texture. The earlier synthetic test used our own fitted head plus a made-up
   detail layer as the truth. It could only find errors the face model can express, so a wrong cheekbone was
   invisible to it. Scores:
   - surface error in mm, by region (cheekbone, nose, lips, eyelids, jaw, ears), against the scan;
   - normal error in degrees;
   - albedo error against the scan's texture.
   Pass: under 1 mm median and under 2 mm at the 90th percentile on the face. Albedo has to be within the scan's
   own colour noise.
2. *Real footage, against its own noise floor.* For a held-out close-up, frame t+1 (16 ms later) is warped onto
   frame t by optical flow. What differs after that is the floor: sensor noise, compression and tiny motion. Our
   render (with the frame's fitted light and expression) is scored against frame t on the same pixels with the same
   measures (per-pixel error, LPIPS, error by band of detail size). Pass: within 1.5x the floor at every band. Until
   then, every report shows the ratio per band and the side-by-side pictures, and calls the result unusable.

**Synthetic renders vary everything the footage varies.** Light (direction, softness, colour, several sources,
coloured stage light), camera (focal length, distance, angle), blur (focus and motion), sensor noise, video
compression at several bitrates, interlacing and deinterlacing artefacts, resizing and sharpening as in a
remastered broadcast, 8-bit clipping, and expression. Each parameter is swept on its own, so we can see which one
breaks which stage.

**Then learn from the synthetic data where hand-made steps fall short.** Small networks trained only on our own
renders of licence-clean scans:
- a geometry refiner (image crop + current mesh rendering -> per-vertex correction);
- a delighting network (crop -> albedo under the scan's known texture);
- a fine-detail network (displacement and albedo above the mesh resolution).
Each is tested on synthetic heads it never saw, then on the real held-out close-ups against the noise floor.

**Truth heads, licence first** (kept out of git like all third-party data):
- Infinite Realities / Lee Perry-Smith scan: CC BY 3.0, small, textured;
- Multiface (Meta): real multi-view 2k images with a tracked mesh per frame, CC BY-NC 4.0; the mini subset is
  under 1 GB;
- free Ten24 and Eisko scans: high resolution, but non-commercial, so private testing only.
