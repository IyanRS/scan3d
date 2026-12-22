"""Checks what goes in before the head is solved (scan3d/face/inputs.py, flame.py) without a network: which shots are kept for judging,
landmarks carried from full frames into the square crops, two videos whose names start alike, and that a head model file can not run code.

    python tests/inputs_term.py
"""
import pickle
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scan3d.face import flame, inputs          # noqa: E402
from scan3d.face.common import WORK            # noqa: E402
from scan3d.head import told_apart             # noqa: E402

FAILED = []


def check(name, good):
    if not good:
        FAILED.append(name)
    print(f"{'ok  ' if good else 'FAIL'} {name}")


rng = np.random.default_rng(0)
# two videos, bursts of close-ups 6 s apart, and one take of a minute without a break
t = np.r_[np.concatenate([k * 6 + np.sort(rng.uniform(0, 2, 5)) for k in range(8)]), np.arange(0, 60, 1.)]
v = np.r_[np.full(40, "a"), np.full(60, "b")]
o = rng.permutation(100)
m = np.empty(100, int)
m[o] = inputs.moments(v[o], t[o])
check("each burst is one moment", all(len(set(m[k * 5:k * 5 + 5])) == 1 for k in range(8)) and len(set(m[:40])) == 8)
check("videos never share a moment", not set(m[:40]) & set(m[40:]))
check("a long take is cut up", max(np.ptp(t[40:][m[40:] == k]) for k in set(m[40:])) <= inputs.LONGEST)

# a white dot in a frame, cut out off centre and not square: its landmark must land on it in the 512 px crop
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    (d / "head" / "crops").mkdir(parents=True)
    n = 6
    x0, y0, w, h = rng.integers(0, 300, n), rng.integers(0, 200, n), rng.integers(300, 900, n), rng.integers(300, 900, n)
    at = np.stack([x0 + w * rng.uniform(.2, .8, n), y0 + h * rng.uniform(.2, .8, n)], 1).round()
    names = [f"x_{i:06d}.png" for i in range(n)]
    for i in range(n):
        im = np.zeros((1200, 1300, 3), np.uint8)
        cv2.circle(im, tuple(int(k) for k in at[i]), 9, (255, 255, 255), -1)
        cv2.imwrite(str(d / "head" / "crops" / names[i]), im[y0[i]:y0[i] + h[i], x0[i]:x0[i] + w[i]])
    np.savez(d / "head" / "frames.npz", crop=names, x0=x0, y0=y0, w=w, h=h, frame=np.arange(n) * 100, video=np.full(n, "none.mp4"))
    np.savez(d / "head" / "landmarks.npz", kp=np.repeat(np.c_[at, np.ones(n)][:, None], 308, 1), noise=np.ones((n, 308)),
        frame=np.arange(n) * 100)
    inputs.crops(d)
    back = rng.permutation(n)                    # the network's order need not be ours
    np.savez(d.joinpath(*WORK) / "stills.npz", frames=np.array(names)[back])
    inputs.marks(d)
    z = dict(np.load(d.joinpath(*WORK) / "crop_kp.npz"))
    off = []
    for n_, k in zip(z["names"], z["kp"][:, 0]):
        g = cv2.imread(str(d / "head" / "rdf" / "crops512" / str(n_)))[..., 0].astype(float)
        yy, xx = np.mgrid[:512, :512]
        off.append(np.hypot((g * xx).sum() / g.sum() - k[0], (g * yy).sum() / g.sum() - k[1]))
    check(f"landmarks land on the dot, worst {max(off):.2f} px", max(off) < .1)
    held = lambda: len((d.joinpath(*WORK) / "held.txt").read_text().split())
    check("some shots are kept for judging", held() == 1)
    fr = dict(np.load(d / "head" / "frames.npz"))
    np.savez(d / "head" / "frames.npz", **{**fr, "frame": np.arange(n)})
    inputs.crops(d)
    check("a single short take keeps some too", held() == 1)

    class Bad:
        def __reduce__(self):
            return print, ("a head model file ran code",)
    (d / "bad.pkl").write_bytes(pickle.dumps(dict(v_template=Bad())))
    try:
        flame.read(d / "bad.pkl")
        check("a file that runs code is refused", False)
    except pickle.UnpicklingError:
        check("a file that runs code is refused", True)
    (d / "good.pkl").write_bytes(pickle.dumps(dict(v_template=np.ones((3, 3))), protocol=2))
    check("plain arrays are read", (flame.read(d / "good.pkl")["v_template"] == 1).all())
    (d / "good5.pkl").write_bytes(pickle.dumps(dict(v_template=np.ones((3, 3))), protocol=5))
    check("newer files too", (flame.read(d / "good5.pkl")["v_template"] == 1).all())

tags = told_apart(["Band live in Paris 1985 one", "Band live in Paris 1985 two", "Interview"])
check("videos whose names start alike get names of their own", len(set(tags.values())) == 3 and tags["Interview"] == "")
print(f"inputs {'FAIL: ' + ', '.join(FAILED) if FAILED else 'PASS'}")
sys.exit(bool(FAILED))
