"""The eye's network: one 640 x 480 picture -> where each of six known things is, how big it looks, how it is turned, and how sure all that is.

Things: 0 1 2 cube red, green, blue; 3 4 5 bin red, green, blue. There is at most one of each, so the answer to "where is it" is one probability spread over all places of the
picture plus "nowhere in it": nothing has to be compared with a threshold, and two places that look alike share the probability.
What the network says is said in pixels only. Lengths follow from the camera's place and the height of the table (eye.py), so a camera that moved does not make the network wrong.
It is told roughly how the camera looks at the table (eight small maps, sight()); it also learned to work without that. While it learns, pictures may be smaller (cheaper); in use they are 640 x 480.

Pixels: continuous, the picture is [0,640] x [0,480], its middle (320,240). Camera R: columns x right, y down, z forward in the arm's frame. One cell = 4 x 4 pixels.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

W, H, CELL = 640, 480, 4
GW, GH = W // CELL, H // CELL                     # 160 x 120 cells
NSEG = 9                                          # 0 rest, 1-3 cubes, 4-6 bins, 7 arm, 8 loose things and people
NG = 8                                            # maps that say how the camera looks at the table
PX = 16.                                          # pixels per unit of the numbers that stand for lengths in the picture
SIZE0 = 64.                                       # apparent size (pixels) that counts as 1
LIFT0 = .05                                       # metres per unit of height above the table
CUBE = dict(off=2, off_b=2, size=1, size_b=1, turn=2, lift=1, lift_b=1, vis=1)                                                          # what is read at a cube's middle
BIN = dict(off=2, off_b=2, size=1, size_b=1, turn=2, lift=1, lift_b=1, vis=1, rim=1, rim_b=1, square=1, upright=1)                      # and at a bin's


# ------------------------------------------------------------------------------------------------ geometry, for whole batches: R (n,3,3), f (n), c (n,2), uv (n,..,2)
def lines(R, f, c, uv):
    """direction of the ray through each pixel, in the arm's frame, one metre of depth long"""
    k = (uv - c[:, None]) / f[:, None, None]; return torch.cat([k, torch.ones_like(k[..., :1])], -1) @ R.transpose(1, 2)


def aim(R, f, c, uv):
    """w: how a pixel moves when its point goes up (times depth over height), and the angle beta: a horizontal direction a is drawn at the angle beta - a, foreshortening undone"""
    d = uv - c[:, None]; w = f[:, None, None] * R[:, None, 2, :2] - d * R[:, None, 2, 2:]
    A = f[:, None, None, None] * R[:, None, :2, :2].transpose(-1, -2) - d[..., :, None] * R[:, None, :2, 2][..., None, :]          # (n, m, image axis, table axis)
    return w, torch.atan2(A[..., 0, 1] + A[..., 1, 0], A[..., 0, 0] - A[..., 1, 1])


def project(R, t, f, c, p):
    """points (n,m,3) -> pixels, depth"""
    v = (p - t[:, None]) @ R; z = v[..., 2]; zz = torch.where(z > .01, z, torch.full_like(z, .01)); return c[:, None] + f[:, None, None] * v[..., :2] / zz[..., None], z


def grid(s, device=None, h=H, w=W):
    """middles of the cells of s x s pixels, as (cells, 2)"""
    y, x = torch.meshgrid(torch.arange(h // s, device=device), torch.arange(w // s, device=device), indexing="ij"); return (torch.stack([x, y], -1).reshape(-1, 2) + .5) * s


def sight(R, t, f, c, tz, known=None, s=8, h=H, w=W):
    """the eight maps (n, 8, 480/s, 640/s): how steeply each pixel looks down, how big things on the table appear there, which way is up, which place of the table it shows, and whether all this is known"""
    n = len(R); shape = n, NG, h // s, w // s; uv = grid(s, R.device, h, w)[None].expand(n, -1, -1).to(R.dtype); d = lines(R, f, c, uv); L = d.norm(dim=-1); down = -d[..., 2]; high = (t[:, 2] - tz).clamp(min=.02)[:, None]
    scale = f[:, None] * down / high; w, _ = aim(R, f, c, uv); w = w / torch.sqrt((w**2).sum(-1, keepdim=True) + (.1 * f[:, None, None])**2); on = down > .02; far = high / down.clamp(min=.02)
    p = t[:, None, :2] + far[..., None] * d[..., :2]; p = torch.where(on[..., None], ((p - torch.tensor([.2, 0.], device=p.device, dtype=p.dtype)) / .3).clamp(-3, 3), torch.zeros_like(p))
    G = torch.stack([down / L, torch.log(scale.clamp(min=100.) / 1000.), (scale / 5000.).clamp(-.5, 2.), w[..., 0], w[..., 1], p[..., 0], p[..., 1], torch.ones_like(L)], 1)
    if known is not None: G = G * known[:, None, None].to(G.dtype)
    return G.reshape(shape)


# ------------------------------------------------------------------------------------------------ the network
class Conv(nn.Module):
    def __init__(self, a, b, k=3, s=1, act=True): super().__init__(); self.c, self.n, self.act = nn.Conv2d(a, b, k, s, k // 2, bias=False), nn.BatchNorm2d(b), act

    def forward(self, x): x = self.n(self.c(x)); return F.relu(x, inplace=True) if self.act else x


class Res(nn.Module):
    def __init__(self, c): super().__init__(); self.a, self.b = Conv(c, c), Conv(c, c, act=False); nn.init.zeros_(self.b.n.weight)

    def forward(self, x): return F.relu(x + self.b(self.a(x)))


class Look(nn.Module):
    """every place looks at every other place: is there a second red thing, what colour is the light, how is the arm standing"""
    def __init__(self, c, h=8): super().__init__(); self.h = h; self.n1, self.n2, self.q, self.o = nn.LayerNorm(c), nn.LayerNorm(c), nn.Linear(c, 3 * c), nn.Linear(c, c); self.m = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))

    def forward(self, t):
        B, N, C = t.shape; q, k, v = self.q(self.n1(t)).reshape(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        t = t + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)); return t + self.m(self.n2(t))


class EyeNet(nn.Module):
    def __init__(self, c=(24, 48, 96, 160, 256), n=(1, 2, 3, 2), up=(1, 1, 1), att=2, d=64, hid=256):
        super().__init__(); self.kw = dict(c=tuple(c), n=tuple(n), up=tuple(up), att=att, d=d, hid=hid); a, b, e, g, h = c; many = lambda m, k: nn.Sequential(*[m() for _ in range(k)])  # noqa: E731
        self.stem = nn.Sequential(Conv(3, a, 3, 2), Conv(a, b, 3, 2)); self.s1 = many(lambda: Res(b), n[0]); self.d2 = Conv(b, e, 3, 2); self.s2 = many(lambda: Res(e), n[1]); self.d3 = Conv(e, g, 3, 2); self.s3 = many(lambda: Res(g), n[2]); self.d4 = Conv(g, h, 3, 2); self.s4 = many(lambda: Res(h), n[3])
        self.g2, self.g4 = nn.Conv2d(NG, e, 1), nn.Conv2d(NG, h, 1); self.at = nn.Parameter(torch.zeros(1, H * W // 1024, h)); nn.init.normal_(self.at, std=.02); self.look = nn.ModuleList([Look(h) for _ in range(att)])
        self.u3, self.k3, self.r3 = Conv(h, g, 1, act=False), Conv(g, g, 1, act=False), many(lambda: Res(g), up[0]); self.u2, self.k2, self.r2 = Conv(g, e, 1, act=False), Conv(e, e, 1, act=False), many(lambda: Res(e), up[1]); self.u1, self.k1, self.r1 = Conv(e, d, 1, act=False), Conv(b, d, 1, act=False), many(lambda: Res(d), up[2])
        self.heat, self.seg, self.none, self.wire = nn.Conv2d(d, 6, 1), nn.Conv2d(d, NSEG, 1), nn.Linear(h, 6), nn.Conv2d(d, 2, 1); nn.init.constant_(self.none.bias, 8.)
        dim = d + e + g + h + NG + 3; mlp = lambda k: nn.Sequential(nn.Linear(dim, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, k))  # noqa: E731
        self.cube, self.bin = mlp(sum(CUBE.values())), mlp(sum(BIN.values()))

    def forward(self, x, g):
        """x: pictures 0..1 (n,3,480,640); g: sight() at 8 pixels. -> maps of the picture; 'point' keeps what ask() needs"""
        up = lambda v: F.interpolate(v, scale_factor=2., mode="nearest"); x1 = self.s1(self.stem((x - .45) / .25)); x2 = self.s2(self.d2(x1) + self.g2(g)); x3 = self.s3(self.d3(x2)); x4 = self.s4(self.d4(x3) + self.g4(F.avg_pool2d(g, 4, ceil_mode=True)))  # noqa: E731
        B, C, h, w = x4.shape; at = self.at if h * w == self.at.shape[1] else F.interpolate(self.at.transpose(1, 2).reshape(1, C, H // 32, W // 32), size=(h, w), mode="bilinear", align_corners=False).flatten(2).transpose(1, 2); t = x4.flatten(2).transpose(1, 2) + at
        for m in self.look: t = m(t)
        x4 = t.transpose(1, 2).reshape(B, C, h, w); y3 = self.r3(F.relu(up(self.u3(x4)) + self.k3(x3))); y2 = self.r2(F.relu(up(self.u2(y3)) + self.k2(x2))); y1 = self.r1(F.relu(up(self.u1(y2)) + self.k1(x1)))
        o = dict(heat=self.heat(y1), none=self.none(t.mean(1)), seg=self.seg(y1), wire=self.wire(y1), point=(y1, y2, y3, x4, g)); return o          # wire: where corners of cubes (0) and rims of bins (1) are; the direction is read from it (eye.turned)

    def ask(self, point, cell):
        """what the network says about thing i when asked at a cell: cell (n,6,k) = y * 160 + x -> cubes (n,3,k,11), bins (n,3,k,15)"""
        n, _, k = cell.shape; GW = point[0].shape[3]; x, y = cell % GW, torch.div(cell, GW, rounding_mode="floor"); V = []
        for m, s in zip(point, (1, 2, 4, 8, 2)): i = (torch.div(y, s, rounding_mode="floor") * m.shape[3] + torch.div(x, s, rounding_mode="floor")).reshape(n, 1, -1).expand(-1, m.shape[1], -1); V.append(m.flatten(2).gather(2, i))
        v = torch.cat(V, 1).transpose(1, 2).reshape(n, 6, k, -1); one = torch.eye(3, device=v.device, dtype=v.dtype).repeat(2, 1)[None, :, None].expand(n, -1, k, -1); v = torch.cat([v, one], -1); return self.cube(v[:, :3]), self.bin(v[:, 3:])

    def answer(self, o, spread=False):
        """the readout: for each thing the chance that it is there, the best place and everything read around it -> (n, 6, 32); see said()"""
        h = o["heat"].float(); n, _, GH, GW = h.shape; z = torch.cat([h.flatten(2), o["none"].float()[..., None]], 2).softmax(2); q = z[..., :-1].reshape(n, 6, GH, GW); m3 = F.avg_pool2d(q, 3, 1, 1) * 9; top = m3.flatten(2).argmax(2); x, y = (top % GW).clamp(1, GW - 2), torch.div(top, GW, rounding_mode="floor").clamp(1, GH - 2)
        e = torch.arange(9, device=h.device); cell = (y[..., None] + torch.div(e, 3, rounding_mode="floor") - 1) * GW + x[..., None] + e % 3 - 1; k = q.flatten(2).gather(2, cell) + 1e-9; k = (k / k.sum(2, keepdim=True))[..., None]
        near = (F.avg_pool2d(q, 9, 1, 4, count_include_pad=True) * 81).flatten(2).gather(2, (y * GW + x)[..., None])[..., 0]; C, B = self.ask([p.to(self.cube[0].weight.dtype) for p in o["point"]], cell); C = F.pad(C.float(), (0, B.shape[-1] - C.shape[-1])); v = torch.cat([C, B.float()], 1)
        at = torch.stack([(cell % GW + .5) * CELL, (torch.div(cell, GW, rounding_mode="floor") + .5) * CELL], -1).float(); v = torch.cat([at + v[..., :2] * PX, v[..., 2:]], -1); v = torch.cat([1 - z[..., -1:], near[..., None], (k * v).sum(2)], -1); return (v, q) if spread else v          # q: how the chance is spread over the cells


def said(row, bin_):
    """names for the numbers of answer(): p (it is in the picture), near (chance that it is in it and at this place), uv, .. ; lengths in pixels, b: Laplace width"""
    o, i = dict(p=row[..., 0], near=row[..., 1]), 2
    for k, m in (BIN if bin_ else CUBE).items(): o[k] = row[..., i] if m == 1 else row[..., i:i + m]; i += m
    o["uv"] = o.pop("off"); return o


def fold(net):
    """for use, not for training: normalisation is folded into the convolutions"""
    for m in net.modules():
        if isinstance(m, Conv) and isinstance(m.n, nn.BatchNorm2d):
            k = m.n.weight / torch.sqrt(m.n.running_var + m.n.eps); c = nn.Conv2d(m.c.in_channels, m.c.out_channels, m.c.kernel_size, m.c.stride, m.c.padding, bias=True, device=k.device, dtype=k.dtype)
            c.weight.data = m.c.weight.data * k[:, None, None, None].data; c.bias.data = (m.n.bias - m.n.running_mean * k).data; m.c, m.n = c, nn.Identity()
    return net.eval()


def spread(b): return math.sqrt(2.) * b          # Laplace width -> standard deviation


if __name__ == "__main__":
    torch.manual_seed(0); e = EyeNet().eval(); n = 2; R = torch.linalg.qr(torch.randn(n, 3, 3))[0]; R = R * torch.linalg.det(R)[:, None, None]; g = sight(R, torch.tensor([[.2, 0, .4]] * n), torch.full((n,), 836.), torch.full((n, 2), 320.), torch.zeros(n)); x = torch.rand(n, 3, H, W)
    with torch.no_grad(): a = e.answer(e(x, g)); b = fold(e).answer(e(x, g))
    print("numbers:", sum(p.numel() for p in e.parameters()) / 1e6, "M; folded differs by", float((a - b).abs().max()), a.shape)
