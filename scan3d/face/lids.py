"""Moving eyelids for the head: each lid turns about the eyeball, all of it at its edge and less and less towards the
crease (upper) or the cheek (lower). The edge is a line over the eyeball, height angle as a function of the way across:
the head's own line + share of closing + a small bend, plus this person's own usual bend."""
import numpy as np

from .common import BALL, CURVE, KP_LO, KP_UP, State


MOST = 1.5                                           # mm that the drawing may move a lid to match its landmarks
NEAR = .3                                            # mm: Rig.near for lids that are not told by landmarks
SLIT = 1.5                                           # mm: an eye open by no more than this is shut if the other one is
# usual size of: share of closing, tilt, bend, twist
SD = np.array([.6, np.radians(6), np.radians(8), np.radians(8)])
UNDER_BROW = .0155                                   # m above the middle of the eye that a lid pulls skin along: a brow stays where it is
GOOD = np.radians(2)                                 # how far one landmark strays from the lid's edge: half a millimetre


class Rig:
    """Lids of one head shape X (V,3)."""
    shut = True                                      # nearly closed counts as closed
    near = 2.                                        # mm: lids this close are closed, as landmarks have them
    ajar = .8                                        # mm more than that: from here on they are as open as landmarks say
    closed = 1.5                                     # mm: an eye drawn less open than this is taken for shut

    def __init__(self, X):
        self.X = X
        self.e = {}
        for e in "LR":
            a, b = BALL[e]
            c = X[a:b].mean(0)
            r0 = np.linalg.norm(X[a:b] - c, axis=1).mean()
            up, lo = CURVE[e]
            x = (X[up[-1]] + X[lo[-1]] - X[up[0]] - X[lo[0]])
            x /= np.linalg.norm(x)
            m = X[list(up) + list(lo)].mean(0) - c
            z = m - x * (m @ x)
            z /= np.linalg.norm(z)
            y = np.cross(z, x)
            y *= np.sign(y[1])
            B = np.stack([x, y, z])
            p = (X - c) @ B.T
            px, ph = p[:, 0], np.arctan2(p[:, 1], p[:, 2])
            dist = np.linalg.norm(p, axis=1)
            rl = np.array([dist[up].mean(), dist[lo].mean()])
            xi, xo = min(px[up].min(), px[lo].min()) - .0015, max(px[up].max(), px[lo].max()) + .0015
            ci, co = (ph[up[0]] + ph[lo[0]]) / 2, (ph[up[-1]] + ph[lo[-1]]) / 2
            g = dict(B=B, r0=r0, rl=rl, span=(xi, xo), U=(np.r_[xi, px[up], xo], np.r_[ci, ph[up], co]),
                L=(np.r_[xi, px[lo], xo], np.r_[ci, ph[lo], co]))
            self.e[e] = g
            U, L = self.line(e, "U", px), self.line(e, "L", px)
            near = (np.arange(len(X)) < 3931) & (p[:, 2] > -.004) & (dist < .034) & (px > xi - .004) & (px < xo
                + .004)
            ease = lambda t: (lambda t: t * t * (3 - 2 * t))(np.clip(t, 0, 1))
            up_ = ph > (U + L) / 2
            ends = ease((px - xi + .004) / .004) * ease((xo + .004 - px) / .004)
            g["wu"], g["wl"] = np.where(near & up_, 1 - ease((ph - U) / np.radians(42)), 0) * ends, np.where(near
                & ~up_, 1 - ease((L - ph) / np.radians(48)), 0) * ends
            g["wu"] = g["wu"] * ease((UNDER_BROW - p[:, 1]) / .008)
            g["ids"] = np.flatnonzero(g["wu"] + g["wl"] > 1e-6)
            g["px"] = px

    def line(self, e, k, x):
        return np.interp(x, *self.e[e][k])

    def basis(self, e, part, x):
        """(..., 4): closing (all the way to the other lid's line at 1), tilt, bend, twist; nothing at the corners but the closing's own."""
        g = self.e[e]
        u = np.clip((2 * x - g["span"][0] - g["span"][1]) / (g["span"][1] - g["span"][0]), -1, 1)
        U, L = self.line(e, "U", x), self.line(e, "L", x)
        return np.stack([(L - U) * (1 if part == 0 else -1), u, u * u - .33, u ** 3 - .6 * u], -1)

    def lines(self, e, c, x):
        """Where the upper and lower edge run, frames by points; the lids never cross. c (N,2,4)"""
        u = self.line(e, "U", x) + c[:, 0] @ self.basis(e, 0, x).T
        l = self.line(e, "L", x) + c[:, 1] @ self.basis(e, 1, x).T
        m = np.minimum(u - l, 0) / 2
        u, l = u - m, l + m
        # points on a closed eye sit on both sides of the lash line, 1 to 2 mm apart: that is shut, not a slit
        if self.shut:
            z = np.array([-.004, 0., .004])
            o = ((self.line(e, "U", z) + c[:, 0] @ self.basis(e, 0, z).T) - (self.line(e, "L", z) + c[:, 1]
                @ self.basis(e, 1, z).T)).mean(1) * 13.3
            k = np.interp(o, [self.near, self.near + self.ajar], [0, 1])[:, None]
            over = (1 - k) * .5 / 13.3
            g = u - l
            low = l + g * .3 * (1 - k)
            u, l = low + g * k + over * .35, low - over * .65
        return u, l

    def allow(self, edge):
        """Landmarks that run outside the edges one sees are that much farther apart on a closed eye too: edge (2,4), how far lid settings
        differ from the landmarks' (see eyelook.line_up)."""
        z = np.array([-.004, 0., .004])
        d = [(self.basis(e, 0, z) @ edge[0] - self.basis(e, 1, z) @ edge[1]).mean() * 13.3 for e in "LR"]
        self.near = float(np.clip(Rig.near + np.mean(d), .3, 4))
        self.closed = Rig.closed * (self.near + .8) / (Rig.near + .8)       # the same landmarks are shut as before

    def move(self, P, c):
        """P (N,V,3) head-space points, c {eye: (N,2,4)}. The edges go exactly to their lines, whatever an expression did to them before."""
        P = P.copy()
        for e, g in self.e.items():
            i = g["ids"]
            o = P[:, BALL[e][0]:BALL[e][1]].mean(1)[:, None]
            full = (P - o) @ g["B"].T
            q = full[:, i]
            t = 0
            for part, w in ((0, g["wu"]), (1, g["wl"])):
                cur = list(CURVE[e][part])
                k = full[:, cur]
                now = np.arctan2(k[..., 1], k[..., 2])
                want = np.stack([np.diagonal(self.lines(e, c[e], k[:, j, 0])[part]) for j in range(len(cur))], 1)
                d = want - now
                t = t + np.stack([np.interp(g["px"][i], g["px"][cur], v) for v in d]) * w[i]
            y, z = q[..., 1], q[..., 2]
            co, si = np.cos(t), np.sin(t)
            out = np.stack([q[..., 0], y * co + z * si, z * co - y * si], 2)
            d = np.linalg.norm(out, axis=2, keepdims=True)
            d0 = np.linalg.norm(q, axis=2, keepdims=True)
            out *= np.maximum(1, np.minimum(g["r0"] + 3e-4, d0) / d)
            P[:, i] = out @ g["B"] + o
        return P


def rig_of(s, gnm=None):
    """The lids of state s. Where GNM found the expressions, an eye a little open is just that: its lids are no landmarks."""
    r = Rig(s.X)
    if s.V is not None if gnm is None else gnm:
        r.near, r.closed = NEAR, Rig.closed * (NEAR + .8) / (Rig.near + .8)
    return r


def with_lids(s, rig, c):
    """The posed heads of state s with lid settings c."""
    if s.V is None:
        return rig.move(s.P, c)
    return s.P + rig.move(s.P, c) - rig.move(s.P, s.first)                       # only what differs from how GNM has them


def on_ball(s, rig, i, e, p, r):
    """Picture points carried to a ball of radius r about the eye: across (m), height angle."""
    c = s.C[i, BALL[e][0]:BALL[e][1]].mean(0)
    ray = np.concatenate([(p - s.pp[i]) / s.f[i], np.ones((len(p), 1))], 1)
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    bq = ray @ c
    D = bq ** 2 - c @ c + r * r
    X = ((ray * (bq - np.sqrt(np.maximum(D, 0)))[:, None] - c) @ s.R[i]) @ rig.e[e]["B"].T
    return X[:, 0], np.arctan2(X[:, 1], X[:, 2]), D > 0


def solve(s, rig, own=None, sig=GOOD, rounds=6):
    """Lid lines of every frame, and this person's own usual bend (own) if not given."""
    data = {}
    learn = own is None
    own = {(e, p): np.zeros(4) for e in "LR" for p in (0, 1)} if learn else own
    c = {e: np.zeros((s.N, 2, 4)) for e in "LR"}
    seen = {e: np.zeros((s.N, 2), bool) for e in "LR"}
    for e in "LR":
        fc = s.face(e)
        for part, ids in enumerate((KP_UP[e], KP_LO[e])):
            for i in range(s.N):
                k = s.kp[i, ids]
                g = (k[:, 2] > .5) & (s.noise[i, ids] < 2.5)
                if fc[i] < .4 or g.sum() < 8:
                    continue
                x, ph, hit = on_ball(s, rig, i, e, k[g, :2], rig.e[e]["rl"][part])
                a, b = rig.e[e]["span"]
                w = hit & (x > a) & (x < b)
                if w.sum() < 6:
                    continue
                data[e, part, i] = (rig.basis(e, part, x[w]), ph[w] - rig.line(e, "UL"[part], x[w]),
                    np.clip(fc[i], .4, 1) ** 2)
                seen[e][i, part] = True
    for r in range(rounds):
        for (e, part, i), (B, y, w0) in data.items():
            m = own[e, part]
            w = w0 / (1 + ((y - B @ c[e][i, part]) / np.radians(4)) ** 2) if r else np.full(len(y), w0)
            A = (B * w[:, None]).T @ B / sig ** 2 + np.diag(1 / SD ** 2)
            c[e][i, part] = np.linalg.solve(A, (B * w[:, None]).T @ y / sig ** 2 + m / SD ** 2)
        if learn:
            for e in "LR":
                for part in (0, 1):
                    k = seen[e][:, part]
                    if k.sum() >= 6:
                        v = np.median(c[e][k, part], 0)
                        own[e, part] = np.r_[0, v[1:]]
    # an eye that can't be read does what the other one does
    for part in (0, 1):
        for e, o in ("LR", "RL"):
            k = ~seen[e][:, part]
            c[e][k, part] = own[e, part]
            j = k & seen[o][:, part]
            c[e][j, part, 0] = c[o][j, part, 0]
    return c, seen, own


def fit_lids(sub):
    """Lid settings of every shot, eyelids_fit.npz and eyelids_held.npz. The person's own lid shape comes from the fitted shots only."""
    own = None
    for tag in ("fit", "held"):
        s = State(sub, tag)
        rig = Rig(s.X)
        c, seen, own = solve(s, rig, own)
        after = s.pix(s.cam(rig.move(s.P, c)))
        np.savez(s.H / f"eyelids_{tag}.npz", names=s.names, L=c["L"], R=c["R"], okL=seen["L"], okR=seen["R"],
            own=np.stack([own[e, p] for e in "LR" for p in (0, 1)]))
        for e in "LR":
            r = []
            for q in (s.q, after):
                want, have, _ = s.opening(e, q)
                r.append(np.nanmedian(np.abs(have - want)))
            print(f"{tag} {e}: lid opening off by {r[0]:.2f} -> {r[1]:.2f} mm typically")


def drawn_edges(p):
    """How far the eye really left open in the drawing is from the landmarks, mm (upper, lower), per shot and eye."""
    s = p.s
    O = {e: np.full((s.N, 2), np.nan) for e in "LR"}
    for i in range(s.N):
        for e in "LR":
            if s.face(e)[i] < .5:
                continue
            C = p.C2[i]
            q = s.f[i] * C[:, :2] / C[:, 2:] + s.pp[i]
            m = q[slice(*BALL[e])].mean(0)
            sd = 36 / s.mm(e)[i]
            bx = (m[0] - sd / 2, m[1] - sd / 2, sd)
            _, _, _, ey = p.layers(i, (bx[0] + .5, bx[1] + .5, sd), 360)
            ey = ey.cpu().numpy()
            up, lo = CURVE[e]
            ax = s.q[i, up[-1]] - s.q[i, up[0]]
            ax /= np.linalg.norm(ax)
            n = s.R[i][:2, 1]
            n = n - ax * (n @ ax)
            n /= np.linalg.norm(n)
            r = [[], []]
            for part, ids in enumerate((KP_UP[e], KP_LO[e])):
                k = s.kp[i, ids]
                k = k[(k[:, 2] > .5) & (s.noise[i, ids] < 2.5), :2]
                if len(k) < 8:
                    break
                mid = np.percentile(k @ ax, [30, 70])
                for pt in k[(k @ ax > mid[0]) & (k @ ax < mid[1])]:
                    t = np.arange(-8, 8, .1)
                    P = ((pt + n * (t / s.mm(e)[i])[:, None] - bx[:2]) * 360 / sd).round().astype(int)
                    ok = ((P >= 0) & (P < 360)).all(1)
                    v = np.zeros(len(t), bool)
                    v[ok] = ey[P[ok, 1], P[ok, 0]]
                    if v.sum() > 2:
                        r[part].append(t[v].max() if part == 0 else t[v].min())
            if r[0] and r[1]:
                O[e][i] = np.median(r[0]), np.median(r[1])
    return O


def corrected(p, c):
    """Settings c changed until the drawing leaves the eyes open as far as the landmarks of p.s say: thick lids cover more than their
    edge line."""
    s = p.s
    say = lambda t: print(f"{s.tag} {t}: upper edge off by {np.nanmedian(np.abs([O[e][:, 0] for e in 'LR'])):.2f} mm, lower "
        f"{np.nanmedian(np.abs([O[e][:, 1] for e in 'LR'])):.2f}")
    c = {e: c[e].copy() for e in "LR"}
    p.set_lids(c)
    O = drawn_edges(p)
    say("lids as fitted")
    first = {e: c[e].copy() for e in "LR"}
    for _ in range(2):
        for e in "LR":
            g = (np.interp(0, *p.rig.e[e]["U"]) - np.interp(0, *p.rig.e[e]["L"])) * 13.3
            k = ~np.isnan(O[e][:, 0])
            fc = np.clip(s.face(e)[k], .6, 1)
            c[e][k, 0, 0] += np.clip(O[e][k, 0], -2, 2) / fc / g * .9
            c[e][k, 1, 0] -= np.clip(O[e][k, 1], -2, 2) / fc / g * .9
            # seen from far below or above a lid's own thickness hides much of the eye: no reason to tear it open
            c[e][:, :, 0] = np.clip(c[e][:, :, 0], first[e][:, :, 0] - MOST / g, first[e][:, :, 0] + MOST / g)
        p.set_lids(c)
        O = drawn_edges(p)
    say("corrected")
    return c


def blinked(rig, c):
    """Settings c with eyes shut that are a slit while the other one is shut: lids close together, and a lash line in a smear or with
    something lying over it is easily read a millimetre or two too wide."""
    z = np.array([-.004, 0., .004])
    way = {e: [rig.basis(e, q, z).mean(0) for q in (0, 1)] for e in "LR"}
    open_ = {e: ((rig.line(e, "U", z) - rig.line(e, "L", z)).mean() + c[e][:, 0] @ way[e][0] - c[e][:, 1] @ way[e][1]) * 13.3 for e in "LR"}
    c = {e: c[e].copy() for e in "LR"}
    for e, o in ("LR", "RL"):
        k = (open_[o] <= rig.near) & (open_[e] > rig.near) & (open_[e] < rig.near + SLIT)
        c[e][k, 0, 0] -= (open_[e][k] - rig.near + .3) / 13.3 / way[e][0][0]
    return c


def open_as_seen(p):
    """Writes the corrected lids to eyelids_<tag>.npz. p a paint.Painter."""
    f = p.s.H / f"eyelids_{p.s.tag}.npz"
    z = dict(np.load(f))
    z.update(corrected(p, {e: z[e] for e in "LR"}))
    np.savez(f, **z)


def own_bend(H):
    """This person's usual lid bends as solve takes them."""
    z = np.load(H / "eyelids_fit.npz")["own"]
    return {(e, q): z[2 * j + q] for j, e in enumerate("LR") for q in (0, 1)}
