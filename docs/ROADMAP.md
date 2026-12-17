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

## Principles

- Everything runs locally.
- No fixes specific to one video or one kind of object; every rule must hold for
  any footage. Thresholds tuned on one sample are noted and re-checked on others.
- Third-party code, model weights, body-model files and any footage or data of a
  real person stay out of the repository. Users download them under their own
  licences (see README).
