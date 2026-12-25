"""Runs in GNM's own Python (see moves.py), not in this project's, on the processor alone: GNM's fit for several pictures of one person,
with the lens known and the person's own head as its resting head.

    python gnm_fit.py JOB.npz OUT.npz
"""
import copy
import dataclasses
import functools
import os
import sys

import numpy as np

job = np.load(sys.argv[1])
os.environ.update(CUDA_VISIBLE_DEVICES="-1", JAX_PLATFORMS="cpu", GNM_CACHE_DIR=str(job["cache"]))

import cv2                                                                             # noqa: E402
import jax.numpy as jnp                                                                # noqa: E402
from gnm.prediction import gnm_loader                                                  # noqa: E402
from gnm.prediction.fitter import bounding_box, collection, first_order_fitter, forward, parameters   # noqa: E402
from gnm.prediction.fitter.losses import face_losses                                   # noqa: E402
from gnm.prediction.fitter.processors import gmr as gmr_step, image_io, intrinsics     # noqa: E402
from gnm.prediction.fitter.processors import landmark_weights, landmarks as landmark_step, pnp_initializer   # noqa: E402
from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario      # noqa: E402
from gnm.prediction.models import catalog                                              # noqa: E402
from gnm.prediction.predictors import gmr, landmarks                                   # noqa: E402
from gnm.prediction.predictors.backends import tflite                                  # noqa: E402
from gnm.shape import gnm_jax, gnm_numpy                                               # noqa: E402

STEPS = 1200
CALM = .2                                            # how dear expressions are: with GNM's own .05 they also bend cheeks and jaw
THREADS = 5


class Known:
    """Faces are where they are known to be, in place of a slow search."""

    def process(self, c, p):
        return dataclasses.replace(c, boxes=bounding_box.BoundingBox.create(jnp.asarray(job["box"], jnp.float32))), p


class Lens(intrinsics.IntrinsicsFromImageSizeProcessor):
    """Each picture's own focal length and middle."""

    def process(self, c, p):
        K, n = job["K"], len(job["K"])
        put = lambda q, v: q.update(jnp.broadcast_to(jnp.asarray(v, jnp.float32)[None, :, None], (1, n, 1, 2)))
        cam = p.camera
        return c, dataclasses.replace(p, camera=dataclasses.replace(cam, focal_length=put(cam.focal_length,
            np.stack([K[:, 0, 0], K[:, 1, 1]], 1)), principal_point=put(cam.principal_point, K[:, :2, 2] + .5)))


def worn(g):
    """GNM with this person's head as its resting head."""
    a = copy.copy(g)
    for k in [k for k in a.__dict__ if isinstance(getattr(type(a), k, None), functools.cached_property)]:
        a.__dict__.pop(k)
    for k, v in (("template_vertex_positions", job["rest"]), ("template_joint_positions", job["joints"])):
        object.__setattr__(a, k, np.asarray(v, getattr(g, k).dtype))
    return a


def main(out):
    v = dict(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
    opt = tflite.TFLiteOptions(num_threads=THREADS)
    points = landmarks.LandmarkModel.from_remote(preset=catalog.LandmarkModelPreset.VIT_LARGE, backend_options=opt, **v)
    guess = gmr.GMRModel.from_remote(preset=catalog.GMRModelPreset.VIT_LARGE, signature="inference_with_camera_to_image",
        backend_options=opt, **v)
    g0 = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, **v)
    g = worn(g0)
    names = [str(n) for n in job["names"]]
    pictures = [cv2.imread(os.path.join(str(job["folder"]), n))[..., ::-1].copy() for n in names]
    b = collection_builder.CollectionBuilder.from_scenario(scenario.Scenario.SINGLE_PERSON_IMAGES, gnm_np=g,
        image_processor=image_io.ImageProcessor.from_images(pictures))
    stages = tuple(dataclasses.replace(s, num_steps=STEPS, learning_rate=presets.warmup_cosine_schedule(STEPS),
        overrides={**s.overrides, "expression_prior.weight": CALM}) for s in presets.same_person_preset())
    gj = gnm_jax.GNM.from_gnm(g)
    fit = first_order_fitter.FirstOrderFitter(stages=stages, losses=face_losses.build_face_loss(gnm_np=g), verbose=False,
        forward_fn=functools.partial(forward.landmark_fitting_forward, gnm_jnp=gj))
    c, p = collection.Collection(), parameters.FittingParameters()
    for step in (b.processors[0], Known(), landmark_step.DenseLandmarksProcessor(model=points, refinement_steps=1), *b.processors[1:],
            landmark_weights.OutOfFrameWeightsProcessor(), Lens(), gmr_step.GMRProcessor(model=guess, gnm_np=g0), None,
            pnp_initializer.GNMPnPInitializer(gnm_np=g), fit):
        if step is None:                             # its guess at the shape started from its own average head: ours starts at none
            zero = p.gnm.identity.update(jnp.zeros_like(jnp.asarray(p.gnm.identity.value)))
            p = dataclasses.replace(p, gnm=dataclasses.replace(p.gnm, identity=zero))
            continue
        c, p = step.process(c, p)
    n, q = len(names), p.gnm
    of = lambda v, *s: np.asarray(v.value, np.float32).reshape(*s)
    own, e, r, t = of(q.identity, -1), of(q.expression, n, -1), of(q.rotations, n, -1, 3), of(q.translation, n, 3)
    ext = np.broadcast_to(np.asarray(p.camera.get_opencv_matrices()[0]), (1, n, 1, 4, 4)).reshape(n, 4, 4)
    posed = np.stack([np.asarray(g(identity=own, expression=a, rotations=b, translation=d)) for a, b, d in zip(e, r, t)])
    np.savez(out, name=names, expression=e, rotations=r, translation=t, ext=ext, posed=posed, identity=own)
    print(f"GNM's fit of {n} shots done", flush=True)


if __name__ == "__main__":
    main(sys.argv[2])
