"""Pen strokes -> 64 x 64 picture -> network. Everything the trainer, the exporter and the tests share.

A sample is a list of points (x, y, 0..255) with a mark on the first point of every stroke. The picture has three channels.
The first holds, for every pixel, how close it lies to the nearest line segment, so the drawing is sharp at any size and
independent of pen speed. The other two hold the direction of that line. Every stroke counts as drawn to the right and
down, however it was drawn, and where two lines are equally close, as in every bend, their directions are averaged. So the
way and the order in which the strokes were made change nothing: a network that saw a trace of them would learn to rely on it.
"""
import math
import numba
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE = 64
MARGIN = 3.0          # pixels around the frame of the drawing
WIDTH = 2.4           # of the line, in pixels
REACH = 2.0           # the frame reaches so many standard deviations of the ink from its centre
PRESS = 3.5           # pixels into which everything beyond the frame is pressed
LEAN = .8             # a stroke from (0, 0) to (x, y) was drawn "forwards" if y + LEAN * x >= 0
SAME = 1e-3           # lines whose squared distances to a pixel differ by less count as equally close
CLOSED = .01          # a stroke that ends so near its beginning (in pixels) has no direction


# --- drawing -----------------------------------------------------------------------------------------------------------
@numba.njit(fastmath=True)
def _frame(x, y, last, k, reach):
    """Where the drawing goes: centre, scale and half size of its frame. A long tail of the last stroke must not shrink the
    character: the frame reaches at most `reach` standard deviations of the ink from its centre. Neat writing gets the plain
    box of its ink. The longer side fills the square, the proportions stay."""
    x0, x1, y0, y1 = x[:k].min(), x[:k].max(), y[:k].min(), y[:k].max()
    tiny = 1e-3 * max(x1 - x0, y1 - y0) + 1e-9
    a, b, c, d = x0, x1, y0, y1
    for _ in range(2):                                                   # the second time only from the ink inside the first frame
        wx = wy = mx = my = sx = sy = 0.
        for i in range(k):
            dx, dy = (0., 0.) if last[i] else (x[i + 1] - x[i], y[i + 1] - y[i])
            if last[i] and i and not last[i - 1]:                        # the end of a stroke is no line; a lone dot counts a little
                continue
            u, v, h = x[i] + dx / 2, y[i] + dy / 2, math.sqrt(dx * dx + dy * dy) + tiny
            if a - tiny <= u <= b + tiny:
                wx, mx, sx = wx + h, mx + h * u, sx + h * (u * u + dx * dx / 12)
            if c - tiny <= v <= d + tiny:
                wy, my, sy = wy + h, my + h * v, sy + h * (v * v + dy * dy / 12)
        cx, cy = mx / wx, my / wy
        fx, fy = reach * math.sqrt(max(0., sx / wx - cx * cx)) + tiny, reach * math.sqrt(max(0., sy / wy - cy * cy)) + tiny
        a, b, c, d = max(x0, cx - fx), min(x1, cx + fx), max(y0, cy - fy), min(y1, cy + fy)
    side = max(b - a, d - c)
    back = (min(side, x1 - x0) - (b - a)) / max((a - x0) + (x1 - b), 1e-12)                       # the shorter side has room for its tails
    a, b = a - (a - x0) * back, b + (x1 - b) * back
    back = (min(side, y1 - y0) - (d - c)) / max((c - y0) + (y1 - d), 1e-12)
    c, d = c - (c - y0) * back, d + (y1 - d) * back
    s = (SIZE - 1 - 2 * MARGIN) / max(side, 1e-6)
    return (a + b) / 2, (c + d) / 2, s, (b - a) / 2, (d - c) / 2


@numba.njit(fastmath=True)
def _press(q, half):
    """What sticks out of the frame is pressed into the margin."""
    over = abs(q) - half
    return q if over <= 0 else math.copysign(half + PRESS * (1 - math.exp(-over / PRESS)), q)


@numba.njit(parallel=True, fastmath=True)
def _paint(xy, new, at, count, strength, drop, turn, seed, out, ok):
    n = out.shape[-1]
    for i in numba.prange(len(at)):
        np.random.seed(seed[i])
        k, s = count[i], strength[i]
        x, y = np.empty(2 * k + 2, np.float64), np.empty(2 * k + 2, np.float64)
        first = np.empty(k + 1, np.bool_)
        first[k] = True
        for j in range(k):
            x[j], y[j], first[j] = xy[at[i] + j, 0] / 255 - .5, xy[at[i] + j, 1] / 255 - .5, new[at[i] + j] or j == 0
        ok[i] = True
        if drop[i]:                                                      # one stroke goes, if enough ink stays without it
            m, all_ = 0, 0.
            length = np.zeros(k + 1)
            for j in range(k):
                m += first[j]
                if not first[j + 1]:
                    length[m] += math.hypot(x[j + 1] - x[j], y[j + 1] - y[j])
            for j in range(1, m + 1):
                all_ += length[j]
            can = 0
            for j in range(1, m + 1):
                can += length[j] >= 20 / 255 and all_ - length[j] > 40 / 255
            ok[i] = can > 0
            if can:
                pick = np.random.randint(can)
                gone = 0
                for j in range(1, m + 1):
                    if length[j] >= 20 / 255 and all_ - length[j] > 40 / 255:
                        if pick == 0:
                            gone = j
                        pick -= 1
                h = r = 0
                for j in range(k):
                    r += first[j]
                    if r != gone:
                        x[h], y[h], first[h] = x[j], y[j], first[j]
                        h += 1
                k = h
                first[k] = True
        if turn:                                                         # a test: half of the strokes drawn the other way round
            j = 0
            while j < k:
                e = j
                while not first[e + 1]:
                    e += 1
                if np.random.random() < .5:
                    x[j:e + 1], y[j:e + 1] = x[j:e + 1][::-1].copy(), y[j:e + 1][::-1].copy()
                j = e + 1
        if s > 0:                                                        # a quick finger or a mouse: points go missing, the line trembles
            lose = .6 * np.random.random() if np.random.random() < .35 else 0.
            shake = .004 + .016 * np.random.random() if np.random.random() < .3 else 0.
            h = 0
            for j in range(k):
                if first[j] or first[j + 1] or np.random.random() >= lose:
                    x[h], y[h], first[h] = x[j] + shake * np.random.normal(), y[j] + shake * np.random.normal(), first[j]
                    h += 1
            k = h
            first[k] = True
        last = np.empty(2 * k + 2, np.bool_)
        if s > 0:
            for j in range(k - 1, -1, -1):                               # a middle point between neighbours, so that straight lines can bend
                e = first[j + 1]
                x[2 * j + 1], y[2 * j + 1] = (x[j], y[j]) if e else ((x[j] + x[2 * j + 2]) / 2, (y[j] + y[2 * j + 2]) / 2)
                x[2 * j], y[2 * j], last[2 * j], last[2 * j + 1] = x[j], y[j], False, e
            k *= 2
            bell = lambda: min(2.5, max(-2.5, np.random.normal()))
            j = 0
            while j < k:                                                 # every stroke shifts, grows and turns a little
                e = j
                while not last[e]:
                    e += 1
                cx, cy = x[j:e + 1].mean(), y[j:e + 1].mean()
                size, tilt, sx, sy = 1 + .04 * s * bell(), .035 * s * bell(), .010 * s * bell(), .010 * s * bell()
                for q in range(j, e + 1):
                    dx, dy = (x[q] - cx) * size, (y[q] - cy) * size
                    x[q], y[q] = cx + dx - tilt * dy + sx, cy + dy + tilt * dx + sy
                j = e + 1
            for f in (1., 2.):                                           # two waves bend the plane
                a, b, c, d = 3.5 * f * np.random.normal(), 3.5 * f * np.random.normal(), 3.5 * f * np.random.normal(), 3.5 * f * np.random.normal()
                u, v = np.random.random() * 2 * math.pi, np.random.random() * 2 * math.pi
                g, h_ = .018 / f * s * np.random.normal(), .018 / f * s * np.random.normal()
                for q in range(k):
                    dx, dy = g * math.sin(a * x[q] + b * y[q] + u), h_ * math.sin(c * x[q] + d * y[q] + v)
                    x[q] += dx
                    y[q] += dy
            th, lean, asp = .07 * s * bell(), .09 * s * bell(), math.exp(.09 * s * bell())
            co, si = math.cos(th), math.sin(th)
            for q in range(k):                                           # the whole turns, leans and changes its proportions
                u, v = x[q] * asp + lean * y[q], y[q] / asp
                x[q], y[q] = co * u - si * v + .0025 * s * np.random.normal(), si * u + co * v + .0025 * s * np.random.normal()
            uni = lambda a, b: a + (b - a) * np.random.random()
            w, zoom, px, py, reach = uni(1.4, 3.6), uni(.86, 1.03), uni(-2., 2.), uni(-2., 2.), uni(1.85, 2.6)
        else:
            for j in range(k):
                last[j] = first[j + 1]
            w, zoom, px, py, reach = WIDTH, 1., 0., 0., REACH
        cx, cy, z, hx, hy = _frame(x, y, last, k, reach)
        z *= zoom
        px, py = px + (SIZE - 1) / 2, py + (SIZE - 1) / 2
        for j in range(k):
            x[j], y[j] = _press((x[j] - cx) * z, hx * z) + px, _press((y[j] - cy) * z, hy * z) + py
        near = np.full((n, n), 1e9)
        kx, ky, many = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
        r = w / 2 + 1
        sign, e = np.ones(k), 0
        for j in range(k):                                               # every stroke counts as drawn to the right and down, however it was drawn
            if last[j]:
                f = y[j] - y[e] + LEAN * (x[j] - x[e])
                sign[e:j + 1] = 0 if abs(f) < CLOSED else math.copysign(1, f)
                e = j + 1
        for which in (False, True):                                      # every pixel: how close is the nearest line segment? Then: which way does it run?
            for j in range(k):
                ax, ay = x[j], y[j]
                bx, by = (ax, ay) if last[j] else (x[j + 1], y[j + 1])
                vx, vy = bx - ax, by - ay
                ll = vx * vx + vy * vy + 1e-6
                if which and ll < 2e-6:                                  # a point is no line
                    continue
                gx, gy = sign[j] * vx / math.sqrt(ll), sign[j] * vy / math.sqrt(ll)
                for v in range(max(0, int(min(ay, by) - r)), min(n - 1, int(max(ay, by) + r) + 1) + 1):
                    for u in range(max(0, int(min(ax, bx) - r)), min(n - 1, int(max(ax, bx) + r) + 1) + 1):
                        t = min(1., max(0., ((u - ax) * vx + (v - ay) * vy) / ll))
                        q_ = (u - ax - t * vx) ** 2 + (v - ay - t * vy) ** 2
                        if not which:
                            near[v, u] = min(near[v, u], q_)
                        elif q_ <= near[v, u] + SAME:
                            kx[v, u] += gx
                            ky[v, u] += gy
                            many[v, u] += 1
        for v in range(n):
            for u in range(n):
                q_ = min(1., max(0., .5 + w / 2 - math.sqrt(near[v, u])))
                m = q_ / max(1., many[v, u])
                out[i, 0, v, u], out[i, 1, v, u], out[i, 2, v, u] = q_, m * kx[v, u], m * ky[v, u]


def paint(samples, i, strength=None, drop=False, g=None, turn=False):
    """Pictures (n, 3, 64, 64) of the drawings i. With a strength the drawing is varied: shape, pen width, size and place.
    With drop, one random stroke is missing where that is possible -> pictures, was it possible."""
    n = len(i)
    out, ok = np.empty((n, 3, SIZE, SIZE), np.float32), np.ones(n, np.bool_)
    zero = np.zeros(n, np.float32)
    _paint(samples.xy.numpy(), samples.new.numpy(), samples.at[i].numpy(), samples.n[i].numpy(), zero if strength is None else np.broadcast_to(strength, n).astype(np.float32),
           np.broadcast_to(drop, n), turn, torch.randint(2 ** 31, (n,), generator=g).numpy(), out, ok)
    return torch.from_numpy(out), torch.from_numpy(ok)


# --- network ----------------------------------------------------------------------------------------------------------
class Squeeze(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv2d(c, c // 8, 1), nn.Conv2d(c // 8, c, 1)

    def forward(self, x):
        return x * torch.sigmoid(self.b(F.relu(self.a(x.mean((2, 3), keepdim=True)))))


class Block(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                               nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), Squeeze(o))
        self.short = nn.Identity() if i == o and stride == 1 else nn.Sequential(
            *([nn.AvgPool2d(2)] if stride == 2 else []), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.f(x) + self.short(x))


class Net(nn.Module):
    """Two answers from one trunk: which character this is (`cls` on the first vector), and whether the drawing is the
    complete and correct character c (`fits` on the second vector)."""

    def __init__(self, classes, ch=(32, 64, 128, 256, 384), blocks=(1, 3, 3, 2), d=256, dc=384, drop=.2):
        super().__init__()
        a, b, c, e, f = ch
        stage = lambda i, o, n: nn.Sequential(Block(i, o, 2), *[Block(o, o) for _ in range(n - 1)])
        self.stem = nn.Sequential(nn.Conv2d(3, a, 3, 1, 1, bias=False), nn.BatchNorm2d(a), nn.ReLU(True),
                                  nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                                  *[Block(b, b) for _ in range(blocks[0])])
        self.s2, self.s3, self.s4 = stage(b, c, blocks[1]), stage(c, e, blocks[2]), stage(e, f, blocks[3])
        self.vec = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(f * 16, d, bias=False), nn.BatchNorm1d(d))
        self.cls = nn.Linear(d, classes)
        self.whole = nn.Sequential(nn.Conv2d(e, 96, 1, bias=False), nn.BatchNorm2d(96), nn.ReLU(True), nn.Flatten(),
                                   nn.Linear(96 * 64, 512, bias=False), nn.BatchNorm1d(512), nn.ReLU(True))
        self.whole_out = nn.Linear(512, dc)
        self.sign, self.sign_bias = nn.Embedding(classes, dc), nn.Embedding(classes, 1)
        self.mix = nn.Sequential(nn.LayerNorm(dc), nn.Linear(dc, 128), nn.ReLU(True), nn.Linear(128, 1))
        nn.init.zeros_(self.mix[3].weight)
        nn.init.normal_(self.sign.weight, std=.05)
        nn.init.zeros_(self.sign_bias.weight)
        nn.init.normal_(self.cls.weight, std=.02)

    def forward(self, x):
        y = self.s3(self.s2(self.stem(x)))
        return self.vec(self.s4(y)), self.whole_out(self.whole(y))

    def fits(self, u, c):
        """Score that the drawing is the whole, correct character c; c is (n,) or (n, k)."""
        z = (u if c.dim() == 1 else u[:, None]) * self.sign(c)
        return z.sum(-1) + self.sign_bias(c)[..., 0] + self.mix(z)[..., 0]


PER_CLASS = ('cls.weight', 'cls.bias', 'sign.weight', 'sign_bias.weight')


# --- samples ----------------------------------------------------------------------------------------------------------
class Samples:
    """A file of drawings: xy (points, uint8), new (packed bits: first point of a stroke), n (points per drawing), char
    (code point), part (0 training, 1 tuning, 2 test), optional writer."""

    def __init__(self, path):
        z = np.load(path)
        self.char = z['char'].astype(np.int64)
        self.writer = z['writer'] if 'writer' in z.files else None
        self.part = z['part']
        self.xy = torch.from_numpy(z['xy'])
        self.new = torch.from_numpy(np.unpackbits(z['new'])[:len(z['xy'])].astype(bool))
        n = z['n'].astype(np.int64)
        self.n = torch.from_numpy(n)
        self.at = torch.from_numpy(np.r_[0, np.cumsum(n)][:-1])

    def get(self, i):
        n = self.n[i]
        r = torch.arange(int(n.max()))
        mask = r[None] < n[:, None]
        q = (self.at[i][:, None] + r[None]).clamp_max(len(self.new) - 1)
        new = self.new[q] & mask
        new[:, 0] = True
        return self.xy[q].float(), new, mask
