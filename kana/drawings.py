"""Drawings for the small kana network: reading, variation, and the pictures, the same as kana.py makes them."""
import math

import numpy as np
import torch
import torch.nn.functional as F

import kana

NAMES = [c for c, _, _ in kana.CHARS]                                    # the answers
INDEX = {c: i for i, c in enumerate(NAMES)}
BASE, MARK = (torch.tensor([row[k] for row in kana.CHARS]) for k in (1, 2))
LARGE = {small: large for large, small in kana.SMALL.items()} | {'ゕ': 'か', 'ゖ': 'け'}
SAME = torch.arange(len(NAMES))                                          # drawn alike, counted as one answer
for a, b in ('ヘへ', 'ベべ', 'ペぺ', 'リり'):
    SAME[INDEX[a]] = INDEX[b]
MOST, STROKES, POINTS = 160, 32, 160                                     # points kept of a drawing, strokes of one, points of a varied one


class Drawings:
    """A file of drawings (../training/prepare/common.py) as tensors of one size: xy, new (first point of a stroke), n, char (answer), part, writer."""

    def __init__(self, path=None, most=None, **own):
        if path:
            z = {k: v for k, v in np.load(path).items()}
            n = z['n'].astype(np.int64)
            if most and most < len(n):                                   # a random part of a large file, only from the training writers
                pick = np.zeros(len(n), bool)
                pick[np.random.RandomState(5).permutation(np.nonzero(z['part'] == 0)[0])[:most]] = True
                line = np.repeat(pick, n)
                z['new'] = np.packbits(np.unpackbits(z['new'])[:len(line)][line])
                z = {k: v if k == 'new' else v[line if k == 'xy' else pick] for k, v in z.items()}
                n = n[pick]
            inside = np.arange(MOST) < n[:, None]
            xy, new = np.zeros((len(n), MOST, 2), np.uint8), np.zeros((len(n), MOST), bool)
            xy[inside], new[inside] = z['xy'], np.unpackbits(z['new'])[:len(z['xy'])]
            new[:, 0] = True
            char = [INDEX.get(LARGE.get(chr(c), chr(c)), -1) for c in z['char']]
            own = dict(xy=xy, new=new, n=n, char=np.array(char), part=z['part'], writer=z['writer'] if 'writer' in z else np.zeros(len(n), int))
        self.fields = list(own)
        for name, v in own.items():
            setattr(self, name, torch.as_tensor(v))

    def __len__(self):
        return len(self.n)

    def take(self, i):
        return Drawings(**{k: getattr(self, k)[i] for k in self.fields})

    def __add__(self, other):
        return Drawings(**{k: torch.cat([getattr(self, k), getattr(other, k)]) for k in self.fields if k in other.fields})

    def dict(self):
        return {k: getattr(self, k) for k in self.fields}

    def points(self, i):
        """-> points within -.5 .. .5, first points of strokes, which points there are"""
        return self.xy[i].float() / 255 - .5, self.new[i], torch.arange(MOST) < self.n[i][:, None]

    def strokes(self, i):
        """One drawing as kana.read takes it."""
        cut = np.nonzero(self.new[i, :self.n[i]].numpy())[0][1:]
        return [s.tolist() for s in np.split(self.xy[i, :self.n[i]].numpy(), cut)]


def pieces(p, new, on, count=kana.PIECES):
    """The line in equal pieces -> their middles, their directions, the length of the line, the stroke of every piece."""
    last = torch.cat([new[:, 1:] | ~on[:, 1:], torch.ones(len(p), 1, dtype=torch.bool)], 1)
    step = torch.where((last | ~on)[..., None], torch.zeros(()), torch.cat([p[:, 1:], p[:, -1:]], 1) - p)
    dot = on & new & last                                                # a stroke of one point is a very short line
    step = step + (dot * .02)[..., None] * torch.tensor([1., 0.])
    size = step.norm(dim=-1)
    total, upto = size.sum(1, True).clamp_min(1e-6), size.cumsum(1)
    at = (torch.arange(count) + .5) * total / count
    j = torch.searchsorted(upto, at).clamp_max(p.shape[1] - 1)
    share = 1 - (upto.gather(1, j) - at) / size.gather(1, j).clamp_min(1e-9)
    pick = lambda v: v.gather(1, j[..., None].expand(-1, -1, 2))
    way = pick(step)
    return pick(p) + share[..., None] * way, way / way.norm(dim=-1, keepdim=True).clamp_min(1e-9), total[:, 0], (new.long().cumsum(1) - 1).clamp(0, STROKES - 1).gather(1, j)


def picture(p, new, on, shake=False):
    """What kana.picture draws; with shake the place and the size differ a little every time."""
    q, way, length, _ = pieces(p, new, on)
    n, side = len(q), kana.SIDE
    low, high = q.amin(1), q.amax(1)
    scale, shift = (side - 1 - 2 * kana.EDGE) / (high - low).amax(1).clamp_min(.02), torch.zeros(n, 2)
    if shake:
        scale, shift = scale * (.86 + .2 * torch.rand(n)), (torch.rand(n, 2) - .5) * .1 * side
    g = ((q - (low + high)[:, None] / 2) * scale[:, None, None] + (side - 1) / 2 + shift[:, None]).clamp(0, side - 1.001)
    corner = g.long()
    x, y = (g - corner).unbind(-1)
    ink = (length * scale / q.shape[1])[:, None].expand(-1, q.shape[1])
    ink = torch.stack([ink, ink * (way[..., 0] ** 2 - way[..., 1] ** 2), ink * 2 * way[..., 0] * way[..., 1]], 1)
    out = torch.zeros(n, 3, side * side)
    for dx in (0, 1):
        for dy in (0, 1):
            part = (x if dx else 1 - x) * (y if dy else 1 - y)
            out.scatter_add_(2, ((corner[..., 1] + dy) * side + corner[..., 0] + dx)[:, None].expand(-1, 3, -1), ink * part[:, None])
    return (out / out[:, :1].clamp_min(1)).view(n, 3, side, side)


def vary(p, new, on, strength):
    """Another hand: strokes cut short, with hooks, moved, resized, turned and run together, a trembling line, a bent plane.
    What the result still is, only the teacher says. -> points (n, POINTS, 2), first points of strokes"""
    n, s = len(p), strength[:, None]
    q, _, _, stroke = pieces(p, new, on, POINTS)
    bell = lambda *size: torch.randn(*size).clamp(-2.5, 2.5)
    chance = lambda much, *size: torch.rand(*size) < much
    each = lambda v: v.gather(1, stroke) if v.dim() == 2 else v.gather(1, stroke[..., None].expand(-1, -1, 2))   # of a stroke -> of its points
    k = torch.arange(POINTS).expand(n, -1)
    first = torch.full((n, STROKES), POINTS).scatter_reduce_(1, stroke, k, 'amin')
    last = torch.zeros(n, STROKES, dtype=torch.long).scatter_reduce_(1, stroke, k, 'amax')
    count = (last - first + 1).clamp_min(1)
    cut = lambda: (chance(.25, n, STROKES) * torch.rand(n, STROKES) * .15 * s.clamp_max(1.5) * count).long()
    kept = torch.minimum(torch.maximum(k, each(first + cut())), each((last - cut()).clamp_min(0)))
    q = q.gather(1, torch.maximum(kept, each(first))[..., None].expand(-1, -1, 2))
    for far in (k - each(first), each(last) - k):                        # a hook at the beginning, at the end
        near = (1 - far / each(2 + 8 * torch.rand(n, STROKES))).clamp_min(0)
        q = q + near[..., None] * each(chance(.18, n, STROKES, 1) * .05 * s[..., None] * bell(n, STROKES, 2))
    many = torch.zeros(n, STROKES).scatter_add_(1, stroke, torch.ones(n, POINTS)).clamp_min(1)
    middle = each(torch.stack([torch.zeros(n, STROKES).scatter_add_(1, stroke, q[..., i]) / many for i in (0, 1)], -1))
    much = torch.where(chance(.3, n, STROKES), 2.5, 1.) * s
    x, y = [(q - middle)[..., i] * each(1 + .07 * much * bell(n, STROKES)) for i in (0, 1)]
    turn = each(.05 * much * bell(n, STROKES))
    q = middle + torch.stack([x - turn * y, y + turn * x], -1) + each(.013 * much[..., None] * bell(n, STROKES, 2))
    for f in (1., 2.):                                                   # two waves bend the plane
        a, start, high = 3.5 * f * torch.randn(n, 1, 4), torch.rand(n, 1, 2) * 2 * math.pi, .022 / f * s * torch.randn(n, 2)
        q = q + torch.stack([high[:, i:i + 1] * torch.sin(a[..., 2 * i] * q[..., 0] + a[..., 2 * i + 1] * q[..., 1] + start[..., i]) for i in (0, 1)], -1)
    turn, lean, wide = .08 * s * bell(n, 1), .11 * s * bell(n, 1), torch.exp(.13 * s * bell(n, 1))
    x, y = q[..., 0] * wide + lean * q[..., 1], q[..., 1] / wide
    q = torch.stack([turn.cos() * x - turn.sin() * y, turn.sin() * x + turn.cos() * y], -1)
    noise = torch.randn(n, 2, POINTS)
    noise = torch.where(chance(.5, n, 1, 1), noise * .5, F.avg_pool1d(noise, 5, 1, 2) * 2)
    q = q + (noise * torch.where(chance(.35, n, 1, 1), .003 + .014 * torch.rand(n, 1, 1), torch.tensor(.0015))).transpose(1, 2)
    new = torch.cat([torch.ones(n, 1, dtype=torch.bool), stroke[:, 1:] != stroke[:, :-1]], 1)
    joined = each(chance(.12, n, STROKES) & chance(.4, n, 1)) & (k > 0)
    low, high = q.amin(1, True), q.amax(1, True)
    return (q - (low + high) / 2) / (high - low).amax(-1, True).clamp_min(1e-6), new & ~joined
