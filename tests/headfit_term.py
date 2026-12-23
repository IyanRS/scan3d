"""Checks the solve of the head (scan3d/face/inputs.py: fit, scan3d/facefit.py) on a made-up person whose shape and lens are known.
The landings stand in for the network and are wrong the way it is wrong: laid out as if from an ordinary distance, whatever the
lens was. The solve must find the lens from the pictures alone, and a groove above the lip that the landings do not show.

    python tests/headfit_term.py
"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from face_made_up import check, done, landmarks, turned                         # noqa: E402

from scan3d.face.common import BALL, F0, MP, SKIN, T32, WORK, gl                # noqa: E402
from scan3d.face.inputs import fit                                              # noqa: E402
from scan3d.facefit import Model, normals                                                # noqa: E402

N, LENS, USUAL, DEEP = 14, 32., 18., 1.6                # shots, true lens and the network's idea of it (deg), depth of the groove (mm)
M = Model(MP)
rng = np.random.default_rng(3)
V0 = M.v.cpu().numpy()
smooth = V0 + M.S[..., :12].cpu().numpy() @ rng.normal(0, .8, 12)
lip = V0[M.lips[0].cpu().numpy()]
lip = lip[np.abs(lip[:, 0]).argmin()]
far = np.hypot((V0[:, 0] - lip[0]) / 5e-3, (V0[:, 1] - lip[1] - .014) / 5e-3)
groove = np.exp(-far ** 2 / 2) * (V0[:, 2] > lip[2] - .02) * SKIN
X = smooth - DEEP * 1e-3 * groove[:, None] * [0, 0, 1]


def cameras(lens, X, scale=1500.):
    f = 256 / np.tan(np.radians(lens) / 2)
    R = np.array([turned(y, p, r) for y, p, r in zip(np.linspace(-55, 55, N)[turn], pit, rol)])
    t = np.zeros((N, 3))
    t[:, 2] = f / scale
    t[:, :2] = -np.einsum("nij,j->ni", R, X[SKIN].mean(0))[:, :2]
    C = np.einsum("nij,vj->nvi", R, X) + t[:, None]
    return R, t, f, C, f * C[..., :2] / C[..., 2:] + 255.5


turn, pit, rol = rng.permutation(N), rng.uniform(-18, 18, N), rng.uniform(-8, 8, N)
R, t, f, C, q = cameras(LENS, X)
landing = cameras(USUAL, smooth)[4] + rng.normal(0, .8, (N, len(X), 2))

# skin with spots of every size, drawn under one soft lamp
tex = sum(cv2.resize(rng.normal(size=(n, n)).astype(np.float32), (1024, 1024), interpolation=cv2.INTER_CUBIC) for n in (48, 128, 256))
tex = T32(np.exp(-.5 + .16 * tex))[None, ..., None].contiguous()
face = torch.tensor(F0[(F0 < BALL["L"][0]).all(1)].astype(np.int32), device="cuda").contiguous()
uvf = M.uvf[torch.tensor((F0 < BALL["L"][0]).all(1), device="cuda")].int().contiguous()
nr = normals(T32(X)[None], face.long())[0]
with tempfile.TemporaryDirectory() as root:
    root = Path(root)
    H = root.joinpath(*WORK)
    H.mkdir(parents=True)
    (root / "head" / "rdf" / "crops512").mkdir()
    names, masks, ctx = np.array([f"made_up_{i:06d}.png" for i in range(N)]), [], gl()
    for i in range(N):
        z = T32(C[i, :, 2])
        d = (z - z.min()) / (z.max() - z.min()) - .5
        p = torch.cat([T32((q[i] + .5) / 256 - 1) * z[:, None], (d * z)[:, None], z[:, None]], 1)
        r, _ = dr.rasterize(ctx, p[None].contiguous(), face, (1024, 1024))
        uv, _ = dr.interpolate(M.uv[None].contiguous(), r, uvf)
        n_, _ = dr.interpolate((nr @ T32([.3, .5, .8])).clamp_min(0)[None, :, None].contiguous(), r, face)
        im = dr.antialias(dr.texture(tex, uv, filter_mode="linear") * (.35 + .65 * n_) * (r[..., 3:] > 0), r, p[None].contiguous(), face)
        im = torch.nn.functional.avg_pool2d(im.permute(0, 3, 1, 2), 2)[0, 0].cpu().numpy()
        masks.append(cv2.resize((r[0, ..., 3] > 0).float().cpu().numpy(), (512, 512), interpolation=cv2.INTER_AREA))
        cv2.imwrite(str(root / "head" / "rdf" / "crops512" / names[i]), (np.clip(im + rng.normal(0, .004, im.shape), 0, 1)[..., None]
            * [200, 220, 255]).astype(np.uint8))
    masks = np.array(masks)
    s = type("S", (), dict(N=N))()
    one = np.full(N, 512)
    np.savez(root / "head" / "frames.npz", crop=names, w=one, h=one, x0=one * 0, y0=one * 0, size_w=one, size_h=one)
    np.savez(H / "stills.npz", frames=names, usable=np.ones(N, bool), seen=np.ones(N, bool), energy=np.zeros(N))
    np.savez(H / "preds.npz", vc=landing / 512)
    np.savez(H / "crop_skin.npz", names=names, skin=masks > .5)
    np.savez(H / "crop_soft.npz", names=names, face=(masks * 255).astype(np.uint8), label=(masks > .5).astype(np.uint8))
    np.savez(H / "crop_kp.npz", names=names, kp=landmarks(s, q, .4, rng), noise=np.full((N, 308), .5))
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        fit(root, "made_up")
    print(said.getvalue().splitlines()[0])
    with np.load(H / "made_up.npz") as z:
        neutral, fov = z["neutral"], z["fov"]

near = SKIN & (np.hypot(V0[:, 0] - lip[0], V0[:, 1] - lip[1] - .02) < .06) & (V0[:, 2] > lip[2] - .05)


def laid(A, B):
    """A turned, shifted and sized onto B by the points near the nose."""
    a, b = A[near] - A[near].mean(0), B[near] - B[near].mean(0)
    U, S, W = np.linalg.svd(b.T @ a)
    Q = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ W))]) @ W
    return (A - A[near].mean(0)) @ Q.T * (np.trace(Q.T @ b.T @ a) / (a ** 2).sum()) + B[near].mean(0)


Y = laid(neutral, X)
off = ((Y - X) * nr.cpu().numpy()).sum(1)[near] * 1e3               # sliding along the skin does not change the shape
w = groove[near]
depth = -((laid(neutral, smooth) - smooth)[near, 2] * 1e3 * w).sum() / (w ** 2).sum()
check("lens, times too wide or too narrow", float(np.exp(abs(np.log(np.median(fov) / LENS)))), 1.3)
check("face off by, mm (median)", float(np.median(np.abs(off))), .35)
check("groove above the lip, share of its depth", float(depth / DEEP), .6, least=True)
done("headfit")
