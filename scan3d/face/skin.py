"""The skin map: every shot carried onto the head's flat map, its light taken out, and lined up with all the others by small
measured shifts, over and over, so that detail adds up instead of blurring."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from ..facefit import Pixels, normals
from . import fine
from .common import EPS, MP, V0, State, T64, cu, enc, gl, lids_of, lin
from .heads import Crops
from .lids import rig_of, with_lids
from .shade import Blockers, smoother, solve, sphere

SPLIT = 25.0                                         # map pixels (at 2048): coarser colour is averaged, finer comes from the sharpest shots
RING = 1.4                                           # mm: width of one ring of lip, counted from the inside of the mouth
RES = 1024                                           # size of the pictures in which shifts are measured


def lids_moved(sub, F):
    """The state of the fitted shots; its heads with their lids moved, in the camera, in the picture and in head space; and which points
    are lid."""
    s_ = State(sub, "fit")
    r_ = rig_of(s_)
    P2 = with_lids(s_, r_, lids_of(s_))
    C2 = s_.cam(P2)
    t = T64
    w = np.zeros(P2.shape[1], bool)
    for e in "LR":
        w[r_.e[e]["ids"][(r_.e[e]["wu"] + r_.e[e]["wl"])[r_.e[e]["ids"]] > .15]] = True
    return s_, t(C2), t(s_.pix(C2)), t(P2), torch.tensor(w, device="cuda")


def native(sub, name):
    """The original crop on its square: picture (log linear, 3xHxH) and pixels per 512-crop pixel."""
    im = cv2.imread(str(sub / "head" / "crops" / name))[..., ::-1]
    h, w = im.shape[:2]
    s = max(h, w)
    q = np.zeros((s, s, 3), np.uint8)
    q[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = im
    return torch.tensor(np.log(lin(q.astype(np.float32) / 255) + EPS), device="cuda", dtype=torch.float32).permute(2,
        0, 1)[None], s / 512


def spread(M, d, g, it=60):
    """Displacements where measured, carried smoothly over the mesh to where they are not."""
    F_ = M.faces[M.use[M.faces].all(1)]
    e = torch.cat([F_[:, [0, 1]], F_[:, [1, 2]], F_[:, [2, 0]]])
    e = torch.cat([e, e.flip(1)])
    n = len(M.v)
    w0 = g.double()[..., None]
    v = d * w0
    for _ in range(it):
        a = torch.zeros_like(v).index_add_(1, e[:, 0], v[:, e[:, 1]])
        c = torch.zeros_like(w0).index_add_(1, e[:, 0], w0[:, e[:, 1]] * 1.0) if _ == 0 else None
        if _ == 0:
            deg = torch.zeros(n, device=d.device, dtype=torch.float64).index_add_(0, e[:, 0],
                torch.ones(len(e), device=d.device, dtype=torch.float64)).clamp_min(1)[None, :, None]
        v = (d * w0 * 2 + a / deg) / (w0 * 2 + 1)
    return v


def clip_of(q, z, w=512):
    z0, z1 = z.min(), z.max()
    return torch.stack([((2 * q[:, 0] + 1) / w - 1) * z, ((2 * q[:, 1] + 1) / w - 1) * z, ((z - z0) / (z1 - z0) * 1.6
        - .8) * z, z], 1)[None].contiguous()


def blur(x, s):
    """Gaussian of s pixels over x (c,T,T); wide ones on a smaller picture."""
    k = max(1, int(s // 3))
    T = x.shape[-1]
    y = torch.nn.functional.avg_pool2d(x[None], k) if k > 1 else x[None]
    r = s / k
    n = int(3 * r) + 1
    g = torch.exp(-torch.arange(-n, n + 1, device=x.device).float() ** 2 / (2 * r * r))
    g = g / g.sum()
    c = len(x)
    y = torch.nn.functional.conv2d(torch.nn.functional.pad(y, (n, n, n, n)), g[None, None, None].expand(c, 1, 1, -1),
        groups=c)
    y = torch.nn.functional.conv2d(y, g[None, None, :, None].expand(c, 1, -1, 1), groups=c)
    return torch.nn.functional.interpolate(y, size=(T, T), mode="bilinear", align_corners=False)[0] if k > 1 else y[0]


def bake(S, FL=None, T=2048, final=True, power=5):
    """The skin map at T x T from every shot, S as from setup, FL each shot's measured shifts. Not final: the plain common skin,
    where it was seen, and each shot's light. power: how strongly the sharpest agreeing shot wins the fine detail."""
    d, M, F, s, seen_, Pp = S
    fcs, uvf, uv = fine.skin()
    uv = torch.cat([uv * 2 - 1, torch.zeros_like(uv[:, :1]), torch.ones_like(uv[:, :1])], 1)[None].contiguous()
    rt, _ = dr.rasterize(gl(), uv, uvf, (T, T))
    on = rt[0, ..., 3] > 0
    N = len(s)
    L, Wt, Q, PN = [], [], [], []
    m1 = T // 512                                    # the light is worked out on a map of 512
    for i in range(N):
        im, k = native(d.sub, str(d.names[s[i]]))
        v = seen_[i]
        r, _ = dr.rasterize(gl(), clip_of(v[:, :2], v[:, 2]), fcs, (1024, 1024))
        zi, _ = dr.interpolate(v[None, :, 2:3].contiguous(), r, fcs)
        zi = torch.where(r[..., 3:] > 0, zi, torch.full_like(zi, 1e6))
        a, _ = dr.interpolate(v[None].contiguous(), rt, fcs)
        a = a[0]
        g = torch.stack([(2 * a[..., 0] + 1) / 512 - 1, (2 * a[..., 1] + 1) / 512 - 1], 2)[None]
        g0 = g
        g = g if FL is None else g + torch.nn.functional.grid_sample(FL[i][None].cuda().float(), g, mode='bilinear',
            align_corners=False)[0].permute(1, 2, 0)[None] * 2 / 512
        smp = lambda x, m="bilinear": torch.nn.functional.grid_sample(x, g, mode=m, align_corners=False)[0]
        mk = torch.tensor(cv2.distanceTransform(d.mask[s[i]].astype(np.uint8), cv2.DIST_L2, 3),
            device="cuda")[None, None]
        mk = ((mk - 2) / 5).clamp(0, 1)
        vis = (a[..., 2] < torch.nn.functional.grid_sample(zi.permute(0, 3, 1, 2), g0, mode='nearest',
            align_corners=False)[0][0] + .004) & on
        c = smp(im)
        w = vis * smp(mk)[0] * ((a[..., 3] - .2).clamp_min(0) / .8)
        # native pixels per mm
        f_ = float(F.lf[i].exp()) * k / float(F.t[i, 2]) / 1e3
        L.append(c.half().cpu())
        Wt.append(w.half().cpu())
        Q.append(f_)
        a = a[::m1, ::m1]
        PN.append(torch.cat([a[..., 4:7], torch.nn.functional.normalize(a[..., 7:10], dim=2)], 2).cpu())
    Q = np.array(Q)
    print(f"sampled {N} frames, native px per mm 10/50/90/max {np.percentile(Q, [10, 50, 90, 100]).round(2)}",
        flush=True)
    # light: per frame, from many directions the head can block, solved in turns with the skin colour on a coarse grid
    st = T // 128
    ks = (slice(None, None, st), slice(None, None, st))
    on_ = on[ks]
    l = torch.stack([x[(slice(None),) + ks] for x in L]).cuda().float()[:, :, on_].transpose(1, 2)
    w = torch.stack([x[ks] for x in Wt]).cuda().float()[:, on_]
    w = w * (l.exp().mean(2) > .012) * (l.exp().amax(2) < .92)
    D = sphere()
    smooth = smoother(D)
    eye = (M.faces >= 3931).all(1)
    solid = M.faces[M.use[M.faces].all(1) | eye].int().contiguous()
    block = lambda i: Blockers(Pp[i].float(), solid, D)
    R = torch.stack([block(i).reach(*PN[i][::4, ::4].cuda()[on_].split(3, 1)) for i in range(N)])
    al = torch.full((l.shape[1], 3), -1.5, device="cuda")
    x = None
    for r in range(10):
        x = solve(R, l - al, w, smooth, x, 12 if r == 0 else 3)
        sh = (R @ x).clamp_min(1e-3).log()
        sh = sh - (sh * w[..., None]).sum((0, 1)) / w.sum()      # overall, light averages to white
        e = l - sh
        rob = w
        for _ in range(4):
            al = (e * rob[..., None]).sum(0) / rob.sum(0).clamp_min(1e-4)[:, None]
            rob = w / (1 + ((e - al).pow(2).mean(2).sqrt() / .15) ** 2)
    level = ((R @ x).clamp_min(1e-3).log() * w[..., None]).sum((0, 1)) / w.sum()
    del R
    lights = x
    # the light on the skin, as a small map per frame, carried a little past the edges of the map
    o1 = on[::m1, ::m1]
    Sh = []
    for i in range(N):
        y = torch.zeros(3, *o1.shape, device="cuda")
        y[:, o1] = (block(i).shade(*PN[i].cuda()[o1].split(3, 1), x[i]) - level).T
        soft = lambda sg: blur(y * o1, sg) / blur(o1[None].float(), sg).clamp_min(1e-3)
        y = torch.where(o1, soft(2.), soft(3.))      # no fine detail comes from the light
        Sh.append(y.half().cpu())
    # merge: robust mean of everything first, each frame's own slow leftover (soft shadow) taken against it, then detail from
    # the sharpest views
    qual = torch.tensor((Q / Q.max()), device="cuda").float()
    mean = None
    mm_ = T / 2048

    def frame(i):
        y = torch.nn.functional.interpolate(Sh[i].cuda().float()[None], size=(T, T), mode="bilinear", align_corners=False)[0]
        return L[i].cuda().float() - y, Wt[i].cuda().float() * ((L[i].cuda().float().exp().amax(0) < .92))
    for r in range(4):
        num, den = torch.zeros(3, T, T, device="cuda"), torch.zeros(1, T, T, device="cuda")
        for i in range(N):
            x, w = frame(i)
            if mean is not None:
                df = x - mean
                rb = 1 / (1 + (df.pow(2).mean(0).sqrt() / .25) ** 2)
                wb = w * rb
                slow = blur(df * wb, 45 * mm_) / blur(wb[None], 45 * mm_).clamp_min(1e-3)
                x = x - slow
                df = x - mean
                w = w / (1 + (df.pow(2).mean(0).sqrt() / .12) ** 2)
            w = w * qual[i] ** .5
            num += x * w
            den += w
        mean = num / den.clamp_min(1e-4)
    if not final:
        return mean, den[0] > .05, Sh
    seen = den[0] > .05
    num, den = torch.zeros(3, T, T, device="cuda"), torch.zeros(1, T, T, device="cuda")
    best = torch.zeros(T, T, device="cuda")
    bi = torch.full((T, T), -1, device="cuda")
    sm = blur(mean * seen, SPLIT * mm_) / blur(seen[None].float(), SPLIT * mm_).clamp_min(1e-3)
    for i in range(N):
        x, w = frame(i)
        df = x - mean
        rb = 1 / (1 + (df.pow(2).mean(0).sqrt() / .25) ** 2)
        wb = w * rb
        f1 = blur(wb[None], SPLIT * mm_).clamp_min(1e-3)
        hi = x - blur(x * wb, SPLIT * mm_) / f1
        agree = blur(1
            / (1 + ((x - mean - blur((x - mean) * wb, 45 * mm_) / blur(wb[None], 45 * mm_).clamp_min(1e-3)).pow(
            2).mean(0, keepdim=True).sqrt() / .15) ** 2), 6 * mm_)[0]
        v = (w * qual[i] * agree * (f1[0] > .02))
        u = v ** power
        num += hi * u
        den += u
        b_ = v > best
        best = torch.where(b_, v, best)
        bi[b_] = i
    out = sm + torch.where(den > 1e-12, num / den.clamp_min(1e-12), torch.zeros_like(num))
    # what no frame saw: smooth inpainting outward
    x, w = torch.where(seen, out, torch.zeros_like(out)), seen.float()[None]
    lev = []
    y, v = x, w
    while y.shape[-1] > 4:
        lev.append((y, v))
        y, v = torch.nn.functional.avg_pool2d((y * v)[None], 2)[0], torch.nn.functional.avg_pool2d(v[None], 2)[0]
        y = y / v.clamp_min(1e-6)
        v = (v > 0).float()
    y = torch.where(v > 0, y, (y * v).sum((1, 2), keepdim=True) / v.sum().clamp_min(1))
    for a_, b_ in lev[::-1]:
        u = torch.nn.functional.interpolate(y[None], size=a_.shape[1:], mode="bilinear", align_corners=False)[0]
        y = torch.where(b_ > 0, a_, u)
    G = lambda x: x.permute(1, 2, 0).cpu().numpy()
    print(f"seen {float(seen.sum() / on.sum()):.0%} of the head, {len(torch.unique(bi)) - 1} shots give detail", flush=True)
    return dict(log=G(y).astype(np.float16), seen=seen.cpu().numpy(), who=bi.cpu().numpy().astype(np.int16),
        frames=d.names[s], light=lights.cpu().numpy(), ppmm=Q)


def setup(sub, name):
    """Where every point of the head lands in every fitted shot, with the corrected lids and lips."""
    d = Crops(sub)
    F, s = d.solved(name)
    M = F.m
    z = np.load(d.H / "eyestate_fit.npz")
    assert np.array_equal(z["names"].astype(str), d.names[s]), "the saved poses are of other shots"
    F.R, F.t = T64(z["R"]), T64(z["t"])              # some were put right since
    P = Pixels(M, d.pictures(s), masks=d.mask[s])
    d_, q_ = P.flows(F)
    _, _, _, C0, q0 = F.project(slice(0, F.N), M.neutral(F.b, F.D))
    g = (q_ > .5) & (d_.norm(dim=2) < 8)
    s_, C, q, Pp, lid = lids_moved(sub, F)
    mv = (q - q0).norm(dim=2)
    g = g & ~lid[None] & (mv < 1.5)
    m = torch.where(g[..., None], q0 + d_ - q, torch.zeros_like(d_))
    dd = spread(M, m, g)
    print(f"lips and jaw corrected by more than 1.5 px at {float((mv > 1.5).double().mean()):.0%} of points",
        flush=True)
    F.R, F.t = T64(s_.R), T64(s_.t)
    # the drawn points of every shot: where in the picture, depth, how squarely seen, where in head space, normal
    fcs, out = fine.skin()[0].long(), []
    for i in range(F.N):
        V = T64(fine.posed(s_, i, Pp[i].cpu().numpy()))
        C = V @ F.R[i].T + F.t[i]
        n = normals(V[None], fcs)[0]
        face = -((n @ F.R[i].T) * C).sum(1) / C.norm(dim=1)
        q = float(s_.f[i]) * C[:, :2] / C[:, 2:] + T64(s_.pp[i]) + fine.points(dd[i].contiguous())
        out.append(torch.cat([q, C[:, 2:], face[:, None], V, n], 1).float())
    return d, M, F, s, out, Pp


def norm_(x, o, sg):
    G = lambda a: cv2.GaussianBlur(a, (0, 0), sg)
    n = G(o) + 1e-4
    m = G(x * o) / n
    v = np.sqrt((G(x * x * o) / n - m * m).clip(0)) + .02
    return ((x - m) / v * o).clip(-3, 3)


def flow_one(a):
    ref, ph, o, pm = a
    ys, xs = np.nonzero(o)
    if len(ys) < 800:
        return np.zeros((2, RES, RES), np.float32), np.nan, np.nan
    y0, y1, x0, x1 = max(ys.min() - 16, 0), ys.max() + 17, max(xs.min() - 16, 0), xs.max() + 17
    ref, ph, o = ref[y0:y1, x0:x1], ph[y0:y1, x0:x1], o[y0:y1, x0:x1].astype(np.float32)
    s0 = max(.35 * pm, .8)
    ref, ph = cv2.GaussianBlur(ref, (0, 0), s0 * .5), cv2.GaussianBlur(ph, (0, 0), s0 * .5)
    A_, B_ = norm_(ref, o, 5 * pm), norm_(ph, o, 5 * pm)
    D = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    D.setFinestScale(0)
    D.setVariationalRefinementIterations(8)
    D.setVariationalRefinementAlpha(40.)
    f = D.calc(Pixels.b8(A_).copy(), Pixels.b8(B_).copy(), None)
    yy, xx = np.mgrid[:o.shape[0], :o.shape[1]].astype(np.float32)

    def ncc(w):
        G = lambda x: cv2.GaussianBlur(x, (0, 0), 2.5 * pm)
        n = G(o) + 1e-4
        ma, mb = G(A_ * o) / n, G(w * o) / n
        return (G(A_ * w * o) / n - ma * mb) / np.sqrt((G(A_ ** 2 * o) / n - ma ** 2).clip(1e-2) * (G(w ** 2 * o) / n
            - mb ** 2).clip(1e-2))
    n0, n1 = ncc(B_), ncc(cv2.remap(B_, xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR))
    c = ((n1 - .4) / .4).clip(0, 1) * o * (n1 > n0 - .02) * (np.hypot(f[..., 0], f[..., 1]) < 3 * pm)
    sg = 1.6 * pm
    w = cv2.GaussianBlur(c, (0, 0), sg)
    out = np.zeros((2, RES, RES), np.float32)
    out[:, y0:y1, x0:x1] = np.stack([cv2.GaussianBlur(f[..., k] * c, (0, 0), sg) / (w + .06) for k in (0, 1)])
    return out, float(np.median(n0[o > 0])), float(np.median(np.hypot(*out[:, y0:y1, x0:x1])[o > 0]) / pm)


def realign(S, FL, mean, seen, Sh):
    """Draw the common skin in every frame, in that frame's light, and measure what shift would bring the photo onto it."""
    d, M, F, s, seen_, Pp = S
    fcs, uvf, uv0 = fine.skin()
    tx = torch.cat([mean, seen[None].float()])[None].permute(0, 2, 3, 1).contiguous()
    yy, xx = torch.meshgrid(*[(torch.arange(RES, device="cuda") + .5) / RES * 2 - 1] * 2, indexing="ij")
    G0 = torch.stack([xx, yy], 2)[None]

    def job(i):
        im, k = native(d.sub, str(d.names[s[i]]))
        v = seen_[i][:, :4]
        r, _ = dr.rasterize(gl(), clip_of(v[:, :2], v[:, 2]), fcs, (RES, RES))
        uv, _ = dr.interpolate(uv0[None].contiguous(), r, uvf)
        n, _ = dr.interpolate(v[None, :, 3:].contiguous(), r, fcs)
        t = dr.texture(tx, uv.contiguous(), filter_mode="linear")[0]
        sh = dr.texture(Sh[i].cuda().float()[None].permute(0, 2, 3, 1).contiguous(), uv.contiguous(), filter_mode="linear")[0]
        ref = (t[..., :3] + sh).mean(2)
        g = G0 if FL is None else G0 + FL[i].cuda().float().permute(1, 2, 0)[None] * 2 / 512
        ph = torch.nn.functional.grid_sample(im, g, align_corners=False)[0].mean(0)
        mk = torch.nn.functional.grid_sample(torch.tensor(cv2.erode(d.mask[s[i]].astype(np.uint8),
            np.ones((3, 3))), device="cuda").float()[None, None], g, align_corners=False)[0, 0] > .9
        o = (r[0, ..., 3] > 0) & (t[..., 3] > .9) & mk & (n[0, ..., 0] > .25)
        pm = float(F.lf[i].exp()) * RES / 512 / float(F.t[i, 2]) / 1e3
        return ref.cpu().numpy(), ph.cpu().numpy(), o.cpu().numpy(), pm
    out, st = [], []
    with ThreadPoolExecutor(4) as ex:
        for a in range(0, F.N, 8):
            for f, n0, mv in ex.map(flow_one, [job(i) for i in range(a, min(a + 8, F.N))]):
                out.append(torch.tensor(f * 512 / RES))
                st.append((n0, mv))
    new = []
    for i, f in enumerate(out):
        if FL is None:
            new.append(f.half())
            continue
        g = G0 + f.cuda()[None].permute(0, 2, 3, 1) * 2 / 512
        new.append((torch.nn.functional.grid_sample(FL[i].cuda().float()[None], g, align_corners=False,
            padding_mode="border")[0] + f.cuda()).half().cpu())
    st = np.array(st)
    print(f"  frames agree with the common skin {np.nanmedian(st[:, 0]):.3f}, shifted by {np.nanmedian(st[:, 1]):.2f} mm "
        f"typically, {np.nanpercentile(st[:, 1], 90):.2f} at most",
        flush=True)
    return new


def inner_lip_colour(m):
    """The strip of lip that faces into the mouth is never seen cleanly (teeth, a microphone): it gets the lower lip's own colour.
    Where the lips touch they lie in deep shade, and divided by the little light there the skin comes out glaring: no part of
    the rim may be lighter than the open lip. Only the broad glow is taken away: the lines of the lips stay."""
    # rings about the inside of the mouth, as wide as the head model's triangles are there
    F, uvf, uv = fine.skin()
    Y, sock = fine.rest(V0), fine.parts("sock") > 0
    ring = np.where(sock, 0, cKDTree(Y[sock]).query(Y)[0] * 1e3 / RING)
    T = m["log"].shape[0]
    uv = torch.cat([uv * 2 - 1, torch.zeros_like(uv[:, :1]), torch.ones_like(uv[:, :1])], 1)[None].contiguous()
    r, _ = dr.rasterize(gl(), uv, uvf, (T, T))
    low = (fine.points(np.load(MP)["jaw_weight"][:, None].astype(float))[:, 0] > .5).astype(float)
    o, _ = dr.interpolate(cu(np.c_[np.interp(ring, [0, 2.6, 3.6], [1, 1, 0]), ring, low])[None].contiguous(), r,
        F)
    o, on, L = o[0].cpu().numpy(), (r[0, ..., 3] > 0).cpu().numpy(), m["log"].astype(np.float32)
    lip = on & (o[..., 1] > 5) & (o[..., 1] < 7.5) & (o[..., 2] > .8)
    own = np.median(L[lip], 0)
    m_, s_ = (on & (o[..., 1] > 2.6)).astype(np.float32), T / 340
    wide = cv2.GaussianBlur(L.mean(2) * m_, (0, 0), s_) / np.maximum(cv2.GaussianBlur(m_, (0, 0), s_), 1e-3)
    over = np.maximum(wide - own.mean() - .1, 0) * np.interp(o[..., 1], [6.5, 8], [1, 0]) * on
    w = (o[..., 0] * on)[..., None]
    return dict(m, log=((L - over[..., None]) * (1 - w) + (own - .3) * w).astype(np.float16))


def lid_rim_colour(m, away=(1.5, 4.), rim=(.7, 1.6)):
    """The edge of a lid and the lining behind it are hardly ever seen, and never without the white of the eye or deep shade: the
    lining gets the colour the lid has beside it (away: from how far to how far off the edge, mm), and up to rim (mm: wholly,
    no longer) from the lining nothing is lighter than that."""
    F, uvf, uv = fine.skin()
    n, L = int(F.max()) + 1, m["log"].astype(np.float32)
    T, Y, inside = L.shape[0], fine.rest(V0)[:n] * 1e3, fine.parts("socket")[:n] > 0
    off = cKDTree(Y[inside]).query(Y)[0]
    at = np.zeros((n, 2))
    at[F.cpu().numpy().ravel()] = uv.cpu().numpy()[uvf.cpu().numpy().ravel()] * T
    x, y = at.astype(int).clip(0, T - 1).T
    lid = np.flatnonzero((off > away[0]) & (off < away[1]) & m["seen"][y, x])
    near = np.flatnonzero(off < 2 * rim[1])
    own = np.zeros((n, 3))
    own[near] = np.median(L[y, x][lid[cKDTree(Y[lid]).query(Y[near], k=25)[1]]], 1)
    pos = torch.cat([uv * 2 - 1, torch.zeros_like(uv[:, :1]), torch.ones_like(uv[:, :1])], 1)[None].contiguous()
    r, _ = dr.rasterize(gl(), pos, uvf, (T, T))
    o, _ = dr.interpolate(cu(np.c_[own, inside, np.interp(off, rim, [1, 0])])[None].contiguous(), r, F)
    on, o = (r[0, ..., 3:] > 0).cpu().numpy(), o[0].cpu().numpy()
    own, w, near = o[..., :3], o[..., 3:4] * on, o[..., 4:] * on
    L = L - np.maximum(L - own, 0) * near
    L = L * (1 - w) + own * w
    d, (y, x) = distance_transform_edt(~on[..., 0], return_indices=True)            # drawing also reads the pixels beside those faces
    beside = (d > 0) & (d < 4) & (np.maximum(w, near)[y, x, 0] > 0)
    L[beside] = L[y, x][beside]
    return dict(m, log=L.astype(np.float16))


def bake_skin(sub, name, tag, rounds=3):
    """skin_<name><tag>.npz: log colour (2048,2048,3), where it was seen, which shot gave the detail."""
    S, FL = setup(sub, name), None
    for k in range(rounds):
        FL = realign(S, FL, *bake(S, FL, 1024, final=False))
        torch.cuda.empty_cache()
    m = lid_rim_colour(inner_lip_colour(bake(S, FL)))
    H = S[0].H
    np.savez(H / f"skin_{name}{tag}.npz", **m)
    x = (np.exp(m["log"].astype(np.float32)) - EPS).clip(0, 1.5)
    k = .5 / np.percentile(x[m["seen"]].mean(1), 90)
    cv2.imwrite(str(H / f"skin_{name}{tag}.png"), (enc((x * k).clip(0, 1)) * 255).astype(np.uint8)[..., ::-1])
