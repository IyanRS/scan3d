# Roadmap

Goal: video(s) of a person in, a realistic unclothed, hairless 3D model of that
person out (SMPL-X based, ready for clothes and hair in Blender), running locally.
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

## Next

1. **Facial expressions per frame.** SMPL-X ships 100 expression shapes, held at
   zero so far. Fit them per frame to the ~200 Sapiens face keypoints (brows,
   eyelids, lip contours, nose, jaw).
   - Each frame's face then matches, which helps outlines and the texture bake.
   - The neutral face is estimated with expressions explained away instead of
     averaged into it.
   - Export expressions as shape keys, so the face can be animated in Blender.
2. **Shape and detail from outlines, in two layers.**
   - *Identity*: one permanent shape (betas + per-vertex offsets) shared by all frames.
   - *Dynamics*: a small, smooth per-frame correction for flexing muscles and soft
     tissue, penalised so only changes the video really supports end up in it.
   Without the split, a flexed muscle in a few frames would be baked into the
   permanent shape.
3. **Fine detail from close-ups.** Look into Gaussian avatars on SMPL-X learned
   from monocular video (e.g. Meta's ExAvatar: body, face expressions and hands).
   Check licences before adopting anything.
4. **Optional upscaling** (off by default, may introduce artifacts).
   - Diffusion upscaling of textures and inpainting of skin never seen.
   - Keep *measured* and *synthesized* detail in separate texture / normal maps,
     so it's always clear which detail came from the footage.

## Principles

- Everything runs locally.
- No fixes specific to one video or one kind of object; every rule must hold for
  any footage. Thresholds tuned on one sample are noted and re-checked on others.
- Third-party code, model weights, body-model files and any footage or data of a
  real person stay out of the repository. Users download them under their own
  licences (see README).
