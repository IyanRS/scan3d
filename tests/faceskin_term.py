"""Checks the lined-up skin map (scan3d/face/skin.py): a made-up skin is photographed on made-up heads, in different light, with shadows, and
with every picture bent by a pixel or two, and the map is baked back with and without lining the pictures up.

    python tests/faceskin_term.py
"""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import nvdiffrast.torch as dr
import torch
from scipy.spatial import cKDTree

from face_made_up import EPS, MP, T32, T64, Model, check, done, gl, heads, write_picture
from scan3d.face import fine as mesh
from scan3d.face.common import V0, enc
from scan3d.face.skin import RING, bake, blur, clip_of, flow_one, inner_lip_colour, lid_rim_colour, realign
from scan3d.face.shade import Blockers, sphere
from scan3d.facefit import normals

rng = np.random.default_rng(4)
torch.manual_seed(4)
grid = lambda n: torch.stack(torch.meshgrid(*[(torch.arange(n, device="cuda") + .5) / n * 2 - 1] * 2, indexing="xy"), 2)[None]

# 1. a known bend between two pictures of the same skin is measured
RES = 1024
x = blur(torch.randn(1, RES, RES, device="cuda"), 2.5)[0]
x = x / x.std() * .12
bend = torch.stack([3 * torch.sin(grid(RES)[0, ..., 1] * 5), 2.5 * torch.cos(grid(RES)[0, ..., 0] * 4)])
y = torch.nn.functional.grid_sample(x[None, None], grid(RES) - bend.permute(1, 2, 0)[None] * 2 / RES, align_corners=False)[0, 0]
ok = np.zeros((RES, RES), bool)
ok[200:800, 200:800] = True
f = flow_one((x.cpu().numpy(), y.cpu().numpy(), ok, 2.5))[0]
inner = slice(260, 740)
off = np.hypot(*(f - bend.cpu().numpy())[:, inner, inner])
check(f"bend of {float(bend.norm(dim=0).median()):.1f} pixels found again, off by", np.median(off), .5)

# 2. the whole map
M = Model(MP)
n, T, K = 14, 1024, 2
E = heads(M, np.linspace(-50, 50, n), seed=4)
P = T64(E["P"])
fcs, uvf, uv0 = mesh.skin()
V = torch.stack([T64(mesh.rest(v)) for v in E["P"].astype(float)])         # the drawn points
C = torch.einsum("nij,nvj->nvi", T64(E["R"]), V) + T64(E["t"])[:, None]
q = (T64(E["f"])[:, None, None] * C[..., :2] / C[..., 2:] + 255.5).float()
z = C[..., 2].float()
nr = normals(V, fcs.long())
fc = (-(torch.einsum("nij,nvj->nvi", T64(E["R"]), nr) * C).sum(2) / C.norm(dim=2)).float()
nr = nr.float()
fine = blur(torch.randn(3, T, T, device="cuda"), 2.)
coarse = blur(torch.randn(3, T, T, device="cuda"), 60.)
skin = np.log(.25) + fine / fine.std() * .10 + coarse / coarse.std() * .12
heads_own = M.faces.int()[M.use[M.faces].all(1)].contiguous()              # casts the shadows
D = sphere()
light = torch.zeros(n, len(D), 3, device="cuda") + .02                    # dim light from everywhere, and two lamps per picture
for i in range(n):
    light[i, torch.tensor(rng.choice(torch.nonzero(D[:, 2] > .2)[:, 0].cpu().numpy(), 2, replace=False))] += T32(rng.uniform(.3, .8, (2, 1)))
with tempfile.TemporaryDirectory() as folder:
    (Path(folder) / "head" / "crops").mkdir(parents=True)
    mask = np.zeros((n, 512, 512), bool)
    for i in range(n):
        S_ = 512 * K
        r, _ = dr.rasterize(gl(), clip_of(q[i], z[i]), fcs, (S_, S_))
        uv, _ = dr.interpolate(uv0[None].contiguous(), r, uvf)
        nn, _ = dr.interpolate(nr[i][None].contiguous(), r, fcs)
        t = dr.texture(skin[None].permute(0, 2, 3, 1).contiguous(), uv.contiguous(), filter_mode="linear")[0]
        at, _ = dr.interpolate(V[i].float()[None].contiguous(), r, fcs)
        on = r[0, ..., 3] > 0
        t[on] += Blockers(P[i].float(), heads_own, D).shade(at[0][on], torch.nn.functional.normalize(nn[0][on], dim=-1), light[i])
        x = (t.exp() - EPS).clamp(0, 1) * on[..., None]
        a = rng.uniform(0, 6, 4)
        g = grid(S_)
        gx, gy = g[0, ..., 0], g[0, ..., 1]
        b = torch.stack([torch.sin(gy * 4 + a[0]) + .5 * torch.cos(gx * 7 + a[1]), torch.cos(gx * 5 + a[2]) + .5 * torch.sin(gy * 6 + a[3])],
            2) * 1.6
        x = torch.nn.functional.grid_sample(x.permute(2, 0, 1)[None], g + b[None] * 2 / 512, align_corners=False)[0].permute(1, 2, 0)
        write_picture(folder, E["names"][i], (enc(x.cpu().numpy()) * 255).round().clip(0, 255).astype(np.uint8)[..., ::-1])
        mask[i] = (x.amax(2) > .02).cpu().numpy()[::K, ::K]
    d = SimpleNamespace(sub=Path(folder), names=E["names"], mask=mask)
    F = SimpleNamespace(N=n, lf=torch.log(T64(E["f"])), t=T64(E["t"]))
    S = (d, M, F, np.arange(n), [torch.cat([q[i], z[i, :, None], fc[i, :, None], V[i].float(), nr[i]], 1) for i in range(n)], P)

    def like(m, seen):
        """Likeness of the fine detail, after moving the map by the smooth shift between the two: the pictures only settle where the
        skin sits on average."""
        g_ = lambda v: v.mean(0).cpu().numpy()
        f = flow_one((g_(m), g_(skin), seen.cpu().numpy(), 2.7))[0]
        m = torch.nn.functional.grid_sample(m[None], grid(T) - T32(f).permute(1, 2, 0)[None] * 2 / T, align_corners=False)[0]
        hp = lambda v: v - blur(v * seen, 6.) / blur(seen[None].float(), 6.).clamp_min(.05)
        a, b, k = hp(m), hp(skin), (blur(seen[None].float(), 6.)[0] > .97)
        a, b = a[:, k], b[:, k]
        return float((a * b).mean() / (a.pow(2).mean() * b.pow(2).mean()).sqrt())
    FL, L = None, []
    for _ in range(3):
        m, seen, c = bake(S, FL, T, final=False)
        L.append(like(m, seen))
        FL = realign(S, FL, m, seen, c)
    out = bake(S, FL, T)
best = like(T32(out["log"].astype(np.float32)).permute(2, 0, 1), T32(out["seen"]) > 0)
# lining up takes away at least half of what is wrong without it
check(f"likeness of the fine detail, lined up (not lined up: {L[0]:.2f})", best, max(.8, (1 + L[0]) / 2), least=True)
u, w = T32(out["log"].astype(np.float32)).permute(2, 0, 1), T32(out["seen"]) > 0
k = lambda v: blur(v * w, 30.)[:, w] / blur(w[None].float(), 30.)[:, w]
e = k(u) - k(skin)
check("slow colour left over from the light, log", float((e - e.median(1, keepdim=True).values).abs().median()), .06)

# 3. a glaring rim, as closed lips leave it, goes; the lines of the lips stay
T = 1024
Y, sock = mesh.rest(V0), mesh.parts("sock") > 0
ring = np.where(sock, 0, np.round(cKDTree(Y[sock]).query(Y)[0] * 1e3 / RING)).astype(int)
at = np.zeros(len(Y), int)
at[fcs.cpu().numpy().ravel()] = uvf.cpu().numpy().ravel()
on_lips = mesh.parts("lips") > 0
px = lambda *k: uv0.cpu().numpy()[at[np.isin(ring, k) & on_lips]] * T
yx = np.stack(np.mgrid[:T, :T], 2) + .5
MM = 1.91                                                                  # map pixels to a mm on the lips
near = lambda *k: cKDTree(px(*k)).query(yx[..., ::-1].reshape(-1, 2))[0].reshape(T, T) / MM           # mm
lines = .1 * np.sin(yx[..., 1] / MM * 2.5)
glow = 1.3 * np.exp(-(near(3) / 3.2) ** 2)
u = inner_lip_colour(dict(log=np.repeat((lines + glow - 1.5)[..., None], 3, 2).astype(np.float16)))["log"][..., 0].astype(float)
k = (near(5) < 2.5) & (near(3) > 2.5)
check("glare on the open lip, before", float(glow[k].max()), .3, least=True)
check("glare left on the rim and the open lip, log", float(np.median(u[near(3, 4) < 2.5]) + 1.5), .2)
check("lines of the open lip kept", float(np.corrcoef(u[k], lines[k])[0, 1]), .85, least=True)
# 4. nor does the lining behind the lids, bright as the white of the eye, and the skin about the eyes stays as it was
Y, inside, corner = Y[:int(fcs.max()) + 1] * 1e3, mesh.parts("socket")[:int(fcs.max()) + 1] > 0, fcs.cpu().numpy()
off = cKDTree(Y[inside]).query(Y)[0][corner].mean(1)
x, y = (uv0[uvf.long()].mean(1).cpu().numpy() * T).astype(int).T
L = np.repeat((lines - 1.5)[..., None], 3, 2)
bright = cKDTree(np.c_[x, y][off < .8]).query(yx[..., ::-1].reshape(-1, 2) - .5)[0].reshape(T, T) < 1.2     # to 1.5 mm
u = lid_rim_colour(dict(log=(L + 2.5 * bright[..., None]).astype(np.float16), seen=np.ones((T, T), bool)))["log"][..., 0].astype(float)
k = inside[corner].all(1)
check("glare left on the lining of the lids, log", float(np.quantile(u[y[k], x[k]], .95) + 1.5), .2)
k = (off > 4) & ~bright[y, x]
check("change of the skin beside, log", float(np.abs(u[y[k], x[k]] - L[y[k], x[k], 0]).max()), .01)
done("faceskin")
