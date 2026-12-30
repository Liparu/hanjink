"""Shared by the preparation scripts: a compact form of drawings, the file format, and the readers of vector sources."""
import gzip
import json
import re
import xml.etree.ElementTree as ET

import numba
import numpy as np

MOST = 160                                                               # points kept of one drawing
TRAIN, TUNE, TEST = 0, 1, 2


@numba.njit
def simplify(x, y, eps, keep):
    """Ramer-Douglas-Peucker: marks the points of one stroke that matter."""
    n = len(x)
    stack = [(0, n - 1)]
    keep[0] = keep[n - 1] = True
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        dx, dy = x[j] - x[i], y[j] - y[i]
        ll = dx * dx + dy * dy
        m, k = 0., -1
        for q in range(i + 1, j):
            t = min(1., max(0., ((x[q] - x[i]) * dx + (y[q] - y[i]) * dy) / ll)) if ll > 0 else 0.
            d = ((x[q] - x[i] - t * dx) ** 2 + (y[q] - y[i] - t * dy) ** 2) ** .5
            if d > m:
                m, k = d, q
        if m > eps:
            keep[k] = True
            stack.append((i, k))
            stack.append((k, j))


def pack(strokes, eps=1.2):
    """Strokes in any unit -> points 0..255 (the longer side fills the range) and marks of stroke beginnings."""
    strokes = [np.asarray(s, float).reshape(-1, 2) for s in strokes if len(s)]
    a = np.concatenate(strokes)
    lo, m = a.min(0), max(np.ptp(a, axis=0).max(), 1e-6)
    scaled = [(s - lo) * 255 / m for s in strokes]
    while True:
        out = []
        for q in scaled:
            keep = np.zeros(len(q), np.bool_)
            simplify(q[:, 0].copy(), q[:, 1].copy(), eps, keep)
            out.append(q[keep])
        if sum(map(len, out)) <= MOST or eps > 60:
            break
        eps *= 1.4
    new = np.zeros(sum(map(len, out)), np.bool_)
    new[np.cumsum([0] + [len(q) for q in out[:-1]])] = True
    return np.concatenate(out)[:MOST].round().astype(np.uint8), new[:MOST]


def save(path, drawings):
    """drawings: (character, strokes or packed pair, part, writer) ..."""
    xy, new, n, char, part, writer = [], [], [], [], [], []
    for c, s, p, w in drawings:
        x, m = s if isinstance(s, tuple) else pack(s)
        xy.append(x)
        new.append(m)
        n.append(len(x))
        char.append(ord(c))
        part.append(p)
        writer.append(w)
    np.savez(path, xy=np.concatenate(xy), new=np.packbits(np.concatenate(new)), n=np.array(n, np.uint8), char=np.array(char, np.int32),
             part=np.array(part, np.int8), writer=np.array(writer, np.int32))
    print(f'{path}: {len(n)} drawings of {len(set(char))} characters; training/tuning/test', np.bincount(np.array(part), minlength=3).tolist(), flush=True)


class Drawings:
    """Reads a file back as strokes."""

    def __init__(self, path):
        z = np.load(path)
        self.xy, self.char, self.part, self.writer = z['xy'], z['char'], z['part'], z['writer'] if 'writer' in z.files else None
        self.new = np.unpackbits(z['new'])[:len(self.xy)].astype(bool)
        self.at = np.r_[0, np.cumsum(z['n'].astype(np.int64))]
        self.count = np.add.reduceat(self.new, self.at[:-1]) if len(self.char) else np.zeros(0, int)

    def __len__(self):
        return len(self.char)

    def strokes(self, i):
        a, b = self.at[i], self.at[i + 1]
        return np.split(self.xy[a:b].astype(float), np.nonzero(self.new[a:b])[0][1:])


def svg(d):
    """An SVG path of M, L, C, S commands -> points."""
    t = re.findall(r'[A-Za-z]|-?\d*\.?\d+(?:e-?\d+)?', d)
    i, cur, out, last, cmd = 0, np.zeros(2), [], None, ''

    def take(k):
        nonlocal i
        v = np.array([float(x) for x in t[i:i + k]])
        i += k
        return v

    while i < len(t):
        if t[i].isalpha():
            cmd = t[i]
            i += 1
        r = cur if cmd.islower() else np.zeros(2)
        c = cmd.upper()
        if c in 'ML':
            cur, last = take(2) + r, None
            out.append(cur)
            if c == 'M':
                cmd = 'l' if cmd == 'm' else 'L'
        elif c in 'CS':
            v = take(6 if c == 'C' else 4).reshape(-1, 2) + r
            p1 = v[0] if c == 'C' else (2 * cur - last if last is not None else cur)
            p2, p3 = v[-2], v[-1]
            for u in np.linspace(0, 1, 13)[1:]:
                out.append((1 - u) ** 3 * cur + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u * u * p2 + u ** 3 * p3)
            cur, last = p3, p2
        else:
            raise ValueError(f'path command {cmd}')
    return np.array(out)


SPACE = '{http://kanjivg.tagaini.net}'


def kanjivg(path):
    """KanjiVG -> {character: (strokes, parts)}; a part is (element, first stroke, behind the last, variant)."""
    text = gzip.open(path, 'rt', encoding='utf8').read()
    assert '<!ENTITY' not in text
    out = {}
    for m in re.finditer(r'<kanji id="kvg:kanji_([0-9a-f]+)">(.*?)</kanji>', text, re.S):
        root = ET.fromstring('<k xmlns:kvg="http://kanjivg.tagaini.net">' + m[2] + '</k>')
        strokes, parts = [], []

        def walk(e):
            a = len(strokes)
            for x in e:
                if x.tag == 'path':
                    strokes.append(svg(x.get('d')))
                else:
                    walk(x)
            name = e.get(SPACE + 'element')
            if e.tag == 'g' and name and not e.get(SPACE + 'part'):
                parts.append((name, a, len(strokes), e.get(SPACE + 'variant') or ''))

        for x in root:
            walk(x)
        if strokes:
            out[chr(int(m[1], 16))] = strokes, parts
    return out


def hanzi(path):
    """Make Me a Hanzi graphics.txt -> {character: strokes} (the middle line of every stroke)."""
    out = {}
    for line in open(path, encoding='utf-8'):
        d = json.loads(line)
        out[d['character']] = [np.array(m, float) * [1, -1] for m in d['medians']]
    return out
