"""Kana for training: handwriting fonts, KanjiVG, and real handwriting where a kana looks like a Chinese character or a part of it
(ロ like 口, ム like a part of 台). Voicing marks are added to the written ones. Every kana gets the same number of drawings.

    python prepare/kana.py data --kanjivg kanjivg.xml.gz
"""
import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np

from common import TRAIN, Drawings, kanjivg, save

COUNT = 240


def main():
    a = argparse.ArgumentParser()
    a.add_argument('data', type=Path)
    a.add_argument('--kanjivg', required=True)
    a = a.parse_args()
    spec = json.loads((a.data / 'ja.json').read_text(encoding='utf-8'))
    is_kana = lambda c: '\u3040' <= c <= '\u30ff'
    kana = [c for c in spec['chars'] if is_kana(c)]
    group = {c: g for g in spec['alike'] for c in g}
    r = np.random.RandomState(8)
    model = kanjivg(a.kanjivg)
    printed, written = {c: [model[c][0]] for c in kana if c in model}, {}
    d = Drawings(a.data / 'font-kana.npz')
    for i in range(len(d)):
        printed.setdefault(chr(d.char[i]), []).append(d.strokes(i))
    d = Drawings(a.data / 'composed-ja.npz')
    for i in np.nonzero((d.part == TRAIN) & (d.char < 0x3100))[0]:
        written.setdefault(chr(d.char[i]), []).append(d.strokes(i))
    for f in (10, 11, 12):
        d = Drawings(a.data / f'pen{f}.npz')
        for c in 'ロニカエタハート':
            other = next(x for x in group[c] if not is_kana(x))
            q = np.nonzero((d.char == ord(other)) & (d.part == TRAIN))[0]
            written.setdefault(c, []).extend(d.strokes(i) for i in r.permutation(q)[:100])
    for c in kana:                                                       # small kana and other twins
        for x in group.get(c, ''):
            if x in written and c not in written:
                written[c] = written[x]
    for c in kana:
        u = unicodedata.normalize('NFD', c)
        if len(u) == 2 and u[0] in written and c in model:
            k = 1 if u[1] == '\u309a' else 2
            body, marks = np.concatenate(model[c][0][:-k]), model[c][0][-k:]
            corner = lambda p: np.array([p[:, 0].max(), p[:, 1].min()])
            mid = np.concatenate(marks).mean(0)
            out = []
            for s in written[u[0]]:
                p = np.concatenate(s)
                size = np.ptp(p, axis=0).max() / np.ptp(body, axis=0).max()
                at = corner(p) + (mid - corner(body)) * size + r.normal(0, 6, 2)
                out.append(s + [(m - mid) * size * r.uniform(.8, 1.35) + at for m in marks])
            written[c] = out
    out = []
    for c in kana:
        p, w = printed.get(c, []), written.get(c, [])
        n = COUNT if not w else COUNT * 5 // 8 if p else 0
        out += [(c, p[i], TRAIN, 0) for i in r.randint(0, len(p), n)] if n and p else []
        out += [(c, w[i], TRAIN, 1) for i in r.randint(0, len(w), COUNT - n)] if w else []
    save(a.data / 'kana.npz', out)
    print('with some handwriting:', ''.join(c for c in kana if c in written))


if __name__ == '__main__':
    main()
