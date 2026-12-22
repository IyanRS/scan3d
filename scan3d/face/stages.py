"""The order in which the face is finished, starting from a solved head shape (head/rdf/held/<fit>.npz, see facefit.py).

    python -m scan3d face SUBJECT FIT [--from STAGE] [--to STAGE] [--lower-edges a,b,c,d,e,f,g]

stage    needs                                  writes (in head/rdf/held)
poses    <fit>.npz, network output per crop     eyestate_{fit,held}.npz     every shot's posed head
lids     eyestate, crop_kp                      eyelids_{fit,held}.npz      lids moved to the landmarks
gaze     eyelids                                eyecal, eyegaze_{fit,held}  iris size, where the eyes look
lips     eyestate, crop_soft                    eyestate, mouthlabels_*     mouths opened as the lip labels say
mouth    eyestate                               mouthfit.npz                average teeth in place
teeth    mouthfit                               teethfit.npz                his or her own teeth
skin     all of the above                       skin_<fit><tag>.npz         skin map
colours  skin, eyegaze, teethfit                eyecolour, mouthcolour      colours of eyes and mouth
score                                                                       comparison with unseen photos

"fit" shots are used to build, "held" shots only to judge.
"""
import importlib
import time

ORDER = ("poses", "lids", "gaze", "lips", "mouth", "teeth", "skin", "colours", "score")


def run(sub, fit, first="poses", last="score", tag="", lower_edges=None):
    at = lambda m: importlib.import_module(f".{m}", __package__)

    def lids():
        at("lids").fit_lids(sub)
        for t in ("fit", "held"):
            at("lids").open_as_seen(at("paint").Painter(sub, t))

    def colours():
        at("paint").learn_eyes(sub, fit, tag)
        at("paint").learn_mouth(sub, fit, tag)

    def score():
        at("judge").skin_score(sub, fit, [tag])
        at("judge").mouth_score(sub, fit, tag)
        at("judge").mouth_brightness(sub, fit, tag)
    do = dict(poses=lambda: at("heads").save_states(sub, fit), lids=lids, gaze=lambda: at("gaze").fit_gaze(sub),
        lips=lambda: at("lips").fit_lips(sub), mouth=lambda: at("mouth_place").place_mouth(sub),
        teeth=lambda: at("teeth_fit").fit_teeth(sub, lower_edges), skin=lambda: at("skin").bake_skin(sub, fit, tag),
        colours=colours, score=score)
    for name in ORDER[ORDER.index(first):ORDER.index(last) + 1]:
        t0 = time.time()
        print(f"== {name}", flush=True)
        do[name]()
        print(f"== {name} took {time.time() - t0:.0f} s", flush=True)
