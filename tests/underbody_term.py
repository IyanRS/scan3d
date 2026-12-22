"""CPU check of the body-under-clothes fit (scan3d.underbody) on a made-up case where the answer is known.

A body model with a random shape is "dressed": its surface is pushed outward over the torso (a tight top, 4 mm),
the legs (loose trousers, 15 mm), the feet (shoes, 8 mm) and the top and back of the head (hair, 25 mm); the rest
stays skin. Points sampled on the dressed surface, with outward normals and 1 mm of noise, stand in for the
avatar's discs. The fit starts from the dressed body itself (shape and offsets, as if registration had fitted
the clothed person exactly) and should find the body underneath. A second fit takes the forearms' skin as tight
clothing and reports how far the estimate there lands from the real skin.

    .venv/Scripts/python.exe tests/underbody_term.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(4)
from scan3d.avatar import part_tables                       # noqa: E402
from scan3d.body_model import SMPLXLite                     # noqa: E402
from scan3d.mesh import vertex_normals                      # noqa: E402
from scan3d.paths import smplx_path                         # noqa: E402
from scan3d.register import PARTS                           # noqa: E402
from scan3d.underbody import GROUPS, fit_underbody          # noqa: E402

model = SMPLXLite(smplx_path("neutral"), num_betas=16)
gen = torch.Generator().manual_seed(0)
beta_t = torch.randn(1, 16, generator=gen) * 0.7
V = model.shaped(beta_t)[0][0]
f = torch.as_tensor(model.faces)
n = vertex_normals(V, f)
vpart, _ = part_tables(model)
names = list(PARTS)


def part(*ps):
    return torch.isin(vpart, torch.tensor([names.index(p) for p in ps]))


push = torch.zeros(len(V))
grp = torch.zeros(len(V), dtype=torch.long)
region = {}
for name, ps, mm, g in (("torso", ("torso",), 4, "upper clothing"),
                        ("legs", ("l_thigh", "r_thigh", "l_shin", "r_shin"), 15, "lower clothing"),
                        ("feet", ("l_foot", "r_foot"), 8, "shoes")):
    m = part(*ps)
    push[m], grp[m], region[name] = mm, GROUPS.index(g), m
head = part("head")
hv = V[head]
hair = head & ((V[:, 1] > hv[:, 1].max() - 0.07) | (V[:, 2] < hv[:, 2].mean() - 0.02))
push[hair], grp[hair], region["hair"] = 25, GROUPS.index("hair"), hair
region["skin"] = grp == 0
region["forearms"] = part("l_farm", "r_farm") & region["skin"]

# the dressed surface (hems softened a little, as cloth drapes), sampled like discs
A_idx = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
for _ in range(2):
    s = torch.zeros(len(V)).index_add_(0, A_idx[:, 0], push[A_idx[:, 1]])
    c = torch.zeros(len(V)).index_add_(0, A_idx[:, 0], torch.ones(len(A_idx)))
    push = torch.maximum(push, s / c * 0.5)
# outward: along the surface normal, except under the hair, which is a smooth envelope around the head (pushing
# thin ears out along their own normals would make a surface that crosses itself)
out = n.clone()
out[hair] = torch.nn.functional.normalize(V[hair] - hv.mean(0), dim=-1)
Vd = V + out * push[:, None] / 1000
nd = vertex_normals(Vd, f)
per_face = 2
w = torch.rand(len(f), per_face, 3, generator=gen)
w = w / w.sum(-1, keepdim=True)
X = (Vd[f][:, None] * w[..., None]).sum(2).reshape(-1, 3)
N = torch.nn.functional.normalize((nd[f][:, None] * w[..., None]).sum(2).reshape(-1, 3), dim=-1)
G = grp[f[:, 0]].repeat_interleave(per_face)            # a face's group: its first corner's
X = X + N * torch.randn(len(X), 1, generator=gen) * 0.001
# N points outward, as the cameras' view of each disc gives it (scan3d.underbody.disc_labels)
vfar = part("l_farm", "r_farm")[f[:, 0]].repeat_interleave(per_face)

betas0 = beta_t + torch.randn(1, 16, generator=gen) * 0.3
offs0 = Vd - model.shaped(betas0)[0][0]


def errors(Vf):
    """Per region: mean signed (+ = estimate outside the true body) and RMS distance, mm."""
    e = ((Vf - V) * n).sum(-1) * 1000
    return {k: (float(e[m].mean()), float(e[m].pow(2).mean().sqrt())) for k, m in region.items()}


def show(title, er):
    print(title + "  " + "  ".join(f"{k} {a:+.1f}/{r:.1f}" for k, (a, r) in er.items()))


start = errors(Vd)
show("start (dressed body), mean/RMS mm:", start)
b, o, rep, _ = fit_underbody(model, betas0, offs0, X, N, G, log=lambda *a: None)
end = errors(model.shaped(b)[0][0] + o)
show("fitted body,          mean/RMS mm:", end)
print("report:", {k: round(v, 3) for k, v in rep.items()})

held = (G == 0) & vfar
b2, o2, rep2, _ = fit_underbody(model, betas0, offs0, X, N, G, held=held, log=lambda *a: None)
chk = errors(model.shaped(b2)[0][0] + o2)
show("forearm skin as cloth, mean/RMS mm:", chk)
print(f"check: real forearm skin vs estimate under 'tight cloth': mean {rep2['check_mean_mm']:+.1f} mm, "
      f"RMS {rep2['check_rms_mm']:.1f} mm")

ok = (end["skin"][1] < 2.0 and abs(end["torso"][0]) < 3.0 and end["legs"][1] < start["legs"][1] * 0.6
      and end["hair"][1] < start["hair"][1] * 0.6 and end["feet"][1] < start["feet"][1] * 0.8
      and rep["outside_share"] < 0.05 and chk["forearms"][1] < 4.0)
print("PASS" if ok else "FAIL")
