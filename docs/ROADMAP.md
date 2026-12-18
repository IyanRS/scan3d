# Roadmap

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
