"""Characters without written samples, put together from parts of real handwriting.

    python prepare/compose.py ja    data --kanjivg kanjivg.xml.gz --hanzi graphics.txt
    python prepare/compose.py zh-tw data --kanjivg kanjivg.xml.gz --hanzi graphics.txt
    python prepare/compose.py zh    data --kanjivg kanjivg.xml.gz --hanzi graphics.txt
    python prepare/compose.py ja    data --kanjivg ... --hanzi ... --test        (from the pen10-test ... files, only for measuring)

KanjiVG says which strokes form which part. A part comes from a character that contains the same part, written with exactly the
strokes of the model, each near its place. Parts of one drawing come from one writer where he wrote them all. For Japanese this
covers the characters that Chinese writers do not write at all or write in another form; strokes without a donor come from the
model, slightly bent. Katakana that look like a part of a character are made the same way.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import TEST, TRAIN, TUNE, Drawings, hanzi, kanjivg, save

KATAKANA = {'イ': '亻', 'ム': '厶', 'ネ': '礻', 'チ': '千', 'ヌ': '又', 'ヒ': '匕', 'ロ': '口', 'ニ': '二', 'カ': '力', 'エ': '工', 'タ': '夕', 'ハ': '八', 'ー': '一',
            'ト': '卜', 'リ': '刂', 'オ': '才', 'マ': 'マ', 'ル': '儿', 'メ': '乂', 'ノ': '丿'}

# rare characters that KanjiVG does not have: their parts and where they stand in its box of 109 x 109
ASSEMBLED = {'嚱': (('口', 8, 32, 32, 64), ('戲', 37, 8, 104, 101)), '㧑': (('扌', 8, 8, 42, 102), ('为', 46, 10, 104, 101)),
             '䝙': (('豸', 8, 8, 44, 102), ('区', 50, 16, 104, 96)), '䯄': (('马', 8, 12, 42, 98), ('呙', 47, 10, 104, 101))}


def assembled(model, plain):
    """Models of these characters; a part is a part or a whole character of KanjiVG, or a character of Make Me a Hanzi."""
    for c, s in plain.items():
        if c not in model:
            model[c] = s, [(c, 0, len(s), '')]
    for c, plan in ASSEMBLED.items():
        if c in model and len(model[c][1]) > 1:
            continue
        strokes, parts = [], []
        for name, x0, y0, x1, y1 in plan:
            s = model[name][0] if name in model else next(m[0][p[1]:p[2]] for m in model.values() for p in m[1] if p[0] == name and not p[3])
            q = np.concatenate(s)
            lo, size = q.min(0), np.maximum(np.ptp(q, axis=0), 1)
            parts.append((name, len(strokes), len(strokes) + len(s), ''))
            strokes += [(t - lo) / size * [x1 - x0, y1 - y0] + [x0, y0] for t in s]
        model[c] = strokes, [(c, 0, len(strokes), ''), *parts]


def ends(strokes):
    """Beginnings and ends of the strokes in a box of size 1."""
    a = np.concatenate(strokes)
    lo, k = a.min(0), max(np.ptp(a, axis=0).max(), 1e-6)
    return np.array([[*(s[0] - lo) / k, *(s[-1] - lo) / k] for s in strokes])


class Composer:
    def __init__(self, model, plain, pen, foreign, part, seed):
        self.model, self.pen, self.part = model, pen, part
        self.rnd = np.random.RandomState(seed)
        self.where = [{} for _ in pen]
        for w, d in zip(self.where, pen):
            use = np.nonzero(d.part == part)[0]
            use = use[np.argsort(d.char[use], kind='stable')]
            c, at = np.unique(d.char[use], return_index=True)
            w.update({chr(x): q for x, q in zip(c, np.split(use, at[1:]))})
        written = {c for w in self.where for c in w}
        self.donors = {}
        for c in sorted(written):
            if c in model and c not in foreign and len(plain.get(c, ())) == len(model[c][0]):
                for name, a, b, variant in model[c][1]:
                    self.donors.setdefault((name, b - a, variant), {}).setdefault(c, (a, b))
        self.good = {}

    def samples(self, c):
        """Drawings of c that follow the model stroke by stroke."""
        if c not in self.good:
            m = ends(self.model[c][0])
            out = []
            for f, (d, w) in enumerate(zip(self.pen, self.where)):
                q = w.get(c, np.zeros(0, int))
                for i in q[d.count[q] == len(m)]:
                    e = np.abs(ends(d.strokes(i)) - m)
                    if e.max() < .34 and e.mean() < .13:
                        out.append((f, i, int(d.writer[i]) + 10000 * f))
            self.good[c] = out
        return self.good[c]

    def split(self, c, a, b, depth=0):
        """The strokes a..b of c as few parts with donors as possible; None = no donor."""
        parts = [p for p in self.model[c][1] if p[1] >= a and p[2] <= b]
        for name, x, y, variant in parts:
            if (x, y) == (a, b):
                key = (name, b - a, variant)
                d = sorted((q for q in self.donors.get(key, {}) if q != c), key=lambda q: len(self.model[q][0]))
                if sum(len(self.samples(q)) for q in d[:12]) >= 3:
                    return [(key, a, b)]
        out, at = [], a
        for name, x, y, variant in sorted((p for p in parts if (p[1], p[2]) != (a, b)), key=lambda p: (p[1], p[1] - p[2])):
            if x < at:
                continue
            if x > at:
                out.append((None, at, x))
            out += self.split(c, x, y, depth + 1) if depth < 5 else [(None, x, y)]
            at = y
        return out + ([(None, at, b)] if at < b else [])

    def bend(self, strokes):
        r, out = self.rnd, []
        for s in strokes:
            k, turn, mid = np.ptp(s, axis=0).max() + 4, r.normal(0, .05), s.mean(0)
            m = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
            t = np.linspace(0, 1, len(s))[:, None]
            out.append((s - mid) @ m.T * r.uniform(.92, 1.08) + mid + r.normal(0, 1.4, 2) + np.sin(np.pi * t * r.uniform(.6, 1.6)) * r.normal(0, .035 * k, 2))
        return out

    def draw(self, c, plan):
        r, model, writer, out = self.rnd, self.model[c][0], None, []
        for key, a, b in plan:
            if key is None:
                out += self.bend(model[a:b])
                continue
            box = np.concatenate(model[a:b])
            lo, hi = box.min(0), box.max(0)
            who = [q for q in self.donors[key] if q != c and self.samples(q)]
            q = who[r.randint(len(who))]
            s = self.samples(q)
            s = [x for x in s if x[2] == writer] or s
            f, i, w = s[r.randint(len(s))]
            writer = writer if writer is not None else w
            x, y = self.donors[key][q]
            piece = self.pen[f].strokes(i)[x:y]
            p = np.concatenate(piece)
            l2, h2 = p.min(0), p.max(0)
            lo, hi = lo + r.normal(0, 1.8, 2), hi + r.normal(0, 1.8, 2)
            size = (hi - lo) / np.maximum(h2 - l2, 6)
            if np.ptp(box, axis=0).min() < .15 * np.ptp(box, axis=0).max():      # a thin part keeps its proportions
                size = np.full(2, np.ptp(box, axis=0).max() / max((h2 - l2).max(), 6))
            out += [(t - (l2 + h2) / 2) * size + (lo + hi) / 2 for t in piece]
        return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('script', choices=['zh', 'zh-tw', 'ja'])
    a.add_argument('data', type=Path)
    a.add_argument('--kanjivg', required=True)
    a.add_argument('--hanzi', required=True)
    a.add_argument('--count', type=int, default=80)
    a.add_argument('--test', action='store_true')
    a.add_argument('--name', default='')
    a = a.parse_args()
    spec = json.loads((a.data / f'{a.script}.json').read_text(encoding='utf-8'))
    foreign = set(json.loads((a.data / 'ja.json').read_text(encoding='utf-8'))['foreign']['pen'])      # KanjiVG is Japanese: donors drawn the same way in both countries
    model, plain = kanjivg(a.kanjivg), hanzi(a.hanzi)
    own = set(model)
    assembled(model, plain)
    pen = [Drawings(a.data / f'pen{v}{"-test" if a.test else ""}.npz') for v in (10, 11, 12)]
    known = {chr(c) for v in (10, 11, 12) for c in np.unique(np.load(a.data / f'pen{v}.npz')['char'])}
    if a.script == 'ja':
        known -= set(spec['foreign']['pen'])
    elif a.script == 'zh-tw':
        known |= {chr(c) for c in np.unique(np.load(a.data / 'image-tw.npz')['char'])}
    out, tell = [], {}
    for part, count, seed in ((TEST, 12 if a.script == 'ja' else 40, 31),) if a.test else ((TRAIN, a.count if a.script == 'ja' else 150, 30), (TUNE, 6 if a.script == 'ja' else 20, 32)):
        k = Composer(model, plain, pen, foreign, part, seed)
        for c in spec['chars']:
            kana = c in KATAKANA
            if c not in own and c not in ASSEMBLED or c not in model or not kana and (c in known or '\u3040' <= c <= '\u30ff'):
                continue
            n = len(model[c][0])
            if kana:
                key = next((q for q in k.donors if q[0] == KATAKANA[c] and q[1] == n and any(k.samples(x) for x in k.donors[q])), None)
                plan = [(key, 0, n)]
            else:
                plan = k.split(c, 0, n)
            real = sum(y - x for key, x, y in plan if key) / n
            tell.setdefault(c, []).append(real)
            if real:
                out += [(c, k.draw(c, plan), part, 0) for _ in range(count * (3 if kana else 1))]
    share = np.array([v[0] for v in tell.values()])
    print(f'{len(share)} characters: whole from handwriting {(share == 1).sum()}, at least half {(share >= .5).sum()}, nothing {(share == 0).sum()}:', ''.join(c for c, v in tell.items() if v[0] == 0))
    save(a.data / f'{a.name}composed-{a.script}{"-test" if a.test else ""}.npz', out)


if __name__ == '__main__':
    main()
