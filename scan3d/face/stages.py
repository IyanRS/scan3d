"""The face from the videos on, stage by stage. Works on any subject whose videos went through `add` and `sapiens`.

    python -m scan3d face SUBJECT [FIT] [--from STAGE] [--to STAGE] [--lower-edges a,b,c,d,e,f,g] [--gnm-expressions]

FIT names the head's solve (head/rdf/held/<fit>.npz), "face" if not given.

stage    needs                                  writes (in head/rdf/held)
crops    the videos, sapiens                    held.txt, head/crops        sharp close-ups
network  crops                                  stills.npz, preds.npz       where the head's points land
marks    stills                                 crop_kp.npz                 lid and iris landmarks
masks    stills                                 crop_skin, crop_soft        bare skin, outlines, mouth labels
fit      all of the above                       <fit>.npz                   the head's shape
poses    <fit>.npz, network output per crop     eyestate_{fit,held}.npz     every shot's posed head; poses that went wrong put
                                                                            right by landmarks
lids     eyestate, crop_kp                      eyelids_{fit,held}.npz      lids moved to the landmarks
moves    eyestate, eyelids                      eyestate, brows_*           mouths opened as the lip labels say, brows as the photos
                                                                            have them; or, if asked for,
         GNM                                    moves_*, brows_*, eyelids_* the whole expression as GNM finds it: nearer at the
                                                                            mouth, so far worse about the eyes
gaze     eyelids                                eyecal, eyegaze_{fit,held}  iris size, where the eyes look
mouth    eyestate                               mouthfit.npz                average teeth in place
teeth    mouthfit                               teethfit.npz                his or her own teeth
skin     all of the above                       skin_<fit><tag>.npz         skin map
colours  skin, eyegaze, teethfit                eyecolour, mouthcolour,     look of eyes, lids and mouth; lids and gaze refined,
                                                                            the fold of the upper lids;
                                                lamps_{fit,held}            lamps mirrored in the eyes
hair     skin, eyestate, crop_soft              groom.npz                   hair, brows, moustache and beard as strands; skin
                                                                            map without them
creases  skin, brows, eyestate, groom           creases.npz                 lines that come and go: across the forehead,
                                                                            between the brows, beside the eyes
score                                                                       comparison with unseen photos

"fit" shots are used to build, "held" shots only to judge.
"""
import importlib
import time

from .common import WORK

ORDER = ("crops", "network", "marks", "masks", "fit", "poses", "lids", "moves", "gaze", "mouth", "teeth", "skin", "colours",
    "hair", "creases", "score")


def run(sub, fit="face", first=None, last="score", tag="", lower_edges=None, gnm_expressions=False):
    """first: where to start; if not given, at the beginning, or after the solve if that is there."""
    if first is None:
        first = "poses" if sub.joinpath(*WORK, f"{fit}.npz").exists() else "crops"
    at = lambda m: importlib.import_module(f".{m}", __package__)

    def lids():
        at("moves").forget(sub)
        at("lids").fit_lids(sub)
        for t in ("fit", "held"):
            at("lids").open_as_seen(at("paint").Painter(sub, t))

    def moves():
        if gnm_expressions:
            return at("moves").find(sub)
        at("moves").forget(sub)
        at("lips").fit_lips(sub)
        at("brows").fit_brows(sub)

    def poses():
        at("moves").forget(sub)
        at("heads").save_states(sub, fit)
        at("brows").right_poses(sub)

    def colours():
        at("paint").learn_eyes(sub, fit, tag)
        at("paint").learn_mouth(sub, fit, tag)

    def score():
        at("judge").skin_score(sub, fit, [tag])
        at("judge").mouth_score(sub, fit, tag)
        at("judge").mouth_brightness(sub, fit, tag)
        at("groom").hair_score(sub, fit, tag)
    do = dict(poses=poses, lids=lids, moves=moves, gaze=lambda: at("gaze").fit_gaze(sub), mouth=lambda: at("mouth_place").place_mouth(sub),
        teeth=lambda: at("teeth_fit").fit_teeth(sub, lower_edges), skin=lambda: at("skin").bake_skin(sub, fit, tag),
        colours=colours, hair=lambda: at("groom").make(sub, fit, tag),
        creases=lambda: at("creases").make(sub, fit, tag), score=score)
    given = at("inputs").STAGES
    do.update({k: (lambda f=f: f(sub)) for k, f in given.items()}, fit=lambda: given["fit"](sub, fit))
    for name in ORDER[ORDER.index(first):ORDER.index(last) + 1]:
        t0 = time.time()
        print(f"== {name}", flush=True)
        do[name]()
        print(f"== {name} took {time.time() - t0:.0f} s", flush=True)
