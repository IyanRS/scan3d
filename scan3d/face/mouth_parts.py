"""Teeth, gums, tongue and palate as plain geometry, sized by a few numbers. Head space, metres: x to the person's left,
y up, z forward. Upper parts are fixed to the skull, lower parts and tongue turn with the jaw."""
import numpy as np

# average adult crowns, mm, middle to back: width along the arch, height, thickness, kind (0 incisor, 1 canine, 2 premolar, 3 molar)


# average adult crowns, mm, middle to back: width along the arch, height, thickness, kind (0 incisor, 1 canine, 2 premolar, 3 molar)
UP = np.array([[8.6, 10.5, 7.0, 0], [6.6, 9.0, 6.0, 0], [7.6, 10.0, 8.0, 1], [7.1, 8.5, 9.0, 2], [6.8, 8.3, 9.0, 2],
    [10.2, 7.5, 11, 3], [9.5, 7.0, 11, 3]])


LO = np.array([[5.4, 8.8, 5.8, 0], [5.9, 9.3, 6.2, 0], [6.8, 10.5, 7.5, 1], [7.1, 8.6, 7.7, 2], [7.1, 8.2, 8.2, 2],
    [11., 7.5, 10.5, 3], [10.5, 7.0, 10, 3]])


NAMES = ["scale", "mid_x", "up_y", "up_z", "up_wide", "up_lean", "up_pitch", "lo_y", "lo_z", "lo_wide", "lo_lean",
    "lo_pitch"]


# start, and how far each may reasonably go (mm, degrees)
START = np.array([.83, 0, 0, 0, 1, 12, 0, 0, 0, 1, 8, 0.])
LOOSE = np.array([.06, 1.0, 2.5, 3.0, .08, 8, 5, 2.5, 3.0, .08, 8, 5.])
TOOTH, GUM, TONGUE, PALATE = 0, 1, 2, 3
NU, NV = 32, 20


def crown(w, h, d, kind):
    """One tooth: root end at y=0, biting edge at y=-h, outer face towards +z; rings (NV+1,NU,3) closed by a point."""
    v = np.linspace(0, 1, NV + 1)[:, None]
    u = np.arange(NU) / NU * 2 * np.pi
    tip = np.clip((v - .80) / .20, 0, 1)
    rnd = np.sqrt(np.clip(1 - tip ** 2 * .97, 0, 1))
    wide = np.interp(v, [0, .2, .6, .85, 1], [.74, .84, 1.0, .99, .95]) if kind != 1 else np.interp(v,
        [0, .2, .55, .75, 1], [.76, .87, 1, .86, .36])
    deep = {0: np.interp(v, [0, .25, .7, 1], [.95, 1, .5, .24]), 1: np.interp(v, [0, .25, .7, 1],
        [.95, 1, .68, .28])}.get(int(kind), np.interp(v, [0, .3, .8, 1], [.92, 1, .92, .74]))
    round_w = 1 - (1 - rnd) * (.28 if kind == 0 else .4)
    round_d = 1 - (1 - rnd) * .75
    p = 2 / (2.9 if kind == 0 else 2.6)
    c, s = np.cos(u), np.sin(u)
    x = np.sign(c) * np.abs(c) ** p * w / 2 * wide * round_w
    z = np.sign(s) * np.abs(s) ** p * d / 2 * deep * round_d
    face = d / 2 * np.interp(v, [0, .35, 1], [.90, 1.0, .72])
    z = z - d / 2 * deep * round_d + face
    y = -h * v * np.ones_like(u)
    y = y + (h * .035 * tip * (2 * x / w) ** 2 if kind == 0 else 0)
    P = np.stack([x, y, z - d / 2], 2)
    return P


def tri_rings(n_ring, n, start=0, wrap=True):
    f = []
    for r in range(n_ring - 1):
        for j in range(n if wrap else n - 1):
            a, b = start + r * n + j, start + r * n + (j + 1) % n
            f += [[a, a + n, b], [b, a + n, b + n]]
    return f


class Arch:
    """The curve of the biting edge's outer face: half an ellipse, sampled by length along it."""
    def __init__(self, a, b):
        th = np.linspace(0, 1.45, 400)
        self.x, self.z = a * np.sin(th), -b * (1 - np.cos(th))
        self.l = np.r_[0, np.cumsum(np.hypot(np.diff(self.x), np.diff(self.z)))]

    # turn about y that faces the tooth outward
    def at(self, l):
        x, z = np.interp(np.abs(l), self.l, self.x), np.interp(np.abs(l), self.l, self.z)
        e = .2
        x2, z2 = np.interp(np.abs(l) + e, self.l, self.x), np.interp(np.abs(l) + e, self.l, self.z)
        ang = np.arctan2(-(z2 - z), x2 - x)
        sg = np.where(np.asarray(l) < 0, -1., 1.)
        return x * sg, z, ang * sg


def row(T, up, arch, lean, dev):
    """All teeth of one jaw in mm; biting edge of the middle teeth at y=0. dev (14,4): per tooth forward mm, longer mm, twist deg,
    sideways lean deg; order right 7..1, left 1..7."""
    V, F, K, W = [], [], [], []
    c0 = np.cumsum(T[:, 0]) - T[:, 0] / 2
    n = 0
    roots = []
    for k in range(14):
        i = 6 - k if k < 7 else k - 7
        sd = -1 if k < 7 else 1
        w, h, d, kind = T[i]
        fwd, lng, tw, sl = dev[k]
        P = crown(w * .985, h + lng, d, kind)
        drop = [0, .8, .1, .5, .9, 1.3, 1.8][i] if up else [0, 0, -.3, .2, .6, 1.0, 1.4][i]
        x, z, an = arch.at(sd * c0[i])
        L = np.radians(lean * np.exp(-(c0[i] / 22) ** 2))
        P = P + [0, h, 0]
        # crown edge leans outward; the edge itself stays put
        P = P @ np.array([[1, 0, 0], [0, np.cos(L), np.sin(L)], [0, -np.sin(L), np.cos(L)]]).T if L else P
        s_ = np.radians(sl)
        P = P @ np.array([[np.cos(s_), -np.sin(s_), 0], [np.sin(s_), np.cos(s_), 0], [0, 0, 1]]).T
        a = an + np.radians(tw)
        P = P @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]).T
        out = np.array([np.sin(an), 0, np.cos(an)])
        P = P + [x, drop - lng, z] + out * fwd
        q = P.reshape(-1, 3)
        V.append(np.r_[q, P[-1].mean(0, keepdims=True)])
        f = tri_rings(NV + 1, NU, n)
        e = n + NV * NU
        f += [[e + j, n + len(q), e + (j + 1) % NU] for j in range(NU)]
        F += f
        K.append(np.full(len(q) + 1, TOOTH))
        W.append(np.full(len(q) + 1, k))
        n += len(q) + 1
        roots.append((P[0].mean(0), P[2].mean(0), d, w))
    return np.concatenate(V), F, np.concatenate(K), np.concatenate(W), roots, n


def gum(roots, n0, up):
    """A soft band around the necks of the teeth, dipping between them."""
    A = np.array([r[0] for r in roots])
    B = np.array([r[1] for r in roots])
    D = np.array([r[2] for r in roots])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
    t = np.linspace(s[0], s[-1], 14 * 6 + 1)
    C = np.stack([np.interp(t, s, A[:, j]) for j in range(3)], 1)
    E = np.stack([np.interp(t, s, B[:, j]) for j in range(3)], 1)
    d = np.interp(t, s, D)
    near = np.abs(t[:, None] - s).min(1) / 4
    ax = C - E
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    tg = np.gradient(C, axis=0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    o = np.cross(ax, tg)
    o *= np.sign((o @ np.array([0, 0, 1.]))[len(o) // 2])
    th = np.arange(14) / 14 * 2 * np.pi
    dip = 1.2 + 1.3 * np.clip(near, 0, 1)
    P = []
    for a in th:
        down = np.sin(a)
        P.append(C + o * (np.cos(a) * (d * .5 + .9))[:, None] + ax * np.where(down > 0, 7 * down,
            dip * down + 0)[:, None])
    P = np.stack(P, 1)
    f = tri_rings(len(t), 14, n0)
    return P.reshape(-1, 3), f


def tongue(arch, w_teeth, lift, back):
    """A flat, soft tongue lying inside the lower teeth."""
    N, M = 26, 24
    u = np.linspace(0, 1, N)
    a = np.arange(M) / M * 2 * np.pi
    half = (arch.x[-1] - 11) * np.sqrt(np.clip(1 - (1 - np.clip(u / .55, 0, 1)) ** 2, 0, 1)) + .3
    z = -9 - back - u * 46
    y = -4 + lift * np.sin(np.pi * np.clip(u * .9 + .12, 0, 1))
    th = np.interp(u, [0, .15, .5, 1], [2.2, 5, 9, 11])
    P = np.stack([half[:, None] * np.cos(a), y[:, None] + th[:, None] * np.sin(a) * np.where(np.sin(a) > 0, .75,
        1) - np.exp(-(half[:, None] * np.cos(a) / 2.2) ** 2) * (np.sin(a) > 0) * 1.0, np.repeat(z[:, None], M, 1)], 2)
    return P.reshape(-1, 3), N, M


def palate(arch, n=16):
    """The roof of the mouth, a dome inside the upper teeth."""
    r = np.linspace(0, 1, n)
    th = np.linspace(-1.45, 1.45, 41)
    o = np.stack([arch.x[-1] * np.sin(th) / np.sin(1.45), np.zeros(41), np.interp(np.abs(th),
        np.linspace(0, 1.45, 400), arch.z)], 1)
    c = np.array([0, 0, arch.z[-1]])
    P = c + (o - c) * (r[:, None, None] * .86)
    P[..., 1] = 8 + 11 * (1 - r[:, None] ** 2.5)
    return P.reshape(-1, 3), n, 41


def build(p, dev=None, lift=4., back=0., anchor=(0, -.0427, .0480)):
    """p as NAMES. Gives (vertices m at rest, faces, kind, tooth number or -1, turns with jaw)."""
    q = dict(zip(NAMES, p))
    dev = np.zeros((28, 4)) if dev is None else dev
    s = q["scale"] * 1e-3
    out = []
    V, F, K, W, J = [], [], [], [], []
    n = 0
    a = np.asarray(anchor)
    for up in (True, False):
        k = "up" if up else "lo"
        T = UP if up else LO
        arch = Arch((29.5 if up else 26.5) * q[k + "_wide"], 50 if up else 47)
        v, f, kd, wh, roots, m = row(T, up, arch, q[k + "_lean"], dev[:14] if up else dev[14:])
        g, gf = gum(roots, m, up)
        f = f + gf
        v = np.r_[v, g]
        kd = np.r_[kd, np.full(len(g), GUM)]
        wh = np.r_[wh, np.full(len(g), -1)]
        if up:
            pv, r, c = palate(arch)
            f = f + tri_rings(r, c, len(v), False)
            v = np.r_[v, pv]
            kd = np.r_[kd, np.full(len(pv), PALATE)]
            wh = np.r_[wh, np.full(len(pv), -1)]
        if not up:
            v = v * [1, -1, 1]
        t = np.radians(q[k + "_pitch"])
        v = v @ np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]).T
        if not up:
            tv, r, c = tongue(arch, None, lift, back)
            f = f + tri_rings(r, c, len(v))
            v = np.r_[v, tv]
            kd = np.r_[kd, np.full(len(tv), TONGUE)]
            wh = np.r_[wh, np.full(len(tv), -1)]
        base = a + np.array([q["mid_x"], q[k + "_y"] + (-1.5 if up else .3), q[k + "_z"] + (0 if up
            else -2.4)]) * 1e-3
        V.append(v * s + base)
        F.append(np.array(f) + n)
        K.append(kd)
        W.append(np.where(wh >= 0, wh + (0 if up else 14), -1))
        J.append(np.full(len(v), not up))
        n += len(v)
    return np.concatenate(V), np.concatenate(F), np.concatenate(K), np.concatenate(W), np.concatenate(J)
