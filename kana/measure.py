"""First answers of kana.py on real handwriting it never saw (Omniglot): python measure.py ../training/data/omniglot-kana.npz [--part 1] [--answers FILE]"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import kana

SAME = {'ヘ': 'へ', 'リ': 'り'}
a = argparse.ArgumentParser(description=__doc__)
a.add_argument('drawings', type=Path)
a.add_argument('--part', type=int, default=2, help='1 the three tuning writers, 2 the seventeen test writers')
a.add_argument('--answers', type=Path, help='write [character, writer, ten answers with probabilities, the first one within its own kana] of every drawing')
a = a.parse_args()
z = np.load(a.drawings)
at, new = np.r_[0, np.cumsum(z['n'].astype(int))], np.unpackbits(z['new'])
rows, spent = [], []
for i in np.nonzero(z['part'] == a.part)[0]:
    xy, first = z['xy'][at[i]:at[i + 1]], new[at[i]:at[i + 1]]
    strokes = [s.tolist() for s in np.split(xy, np.nonzero(first)[0][1:])]
    t = time.perf_counter()
    found = kana.read(strokes)
    spent.append(time.perf_counter() - t)
    char = chr(z['char'][i])
    own = kana.HIRAGANA if char in kana.HIRAGANA else kana.KATAKANA
    rows.append((char, int(z['writer'][i]), found, kana.read(strokes, only=own, count=1)[0][0]))
print(f'{len(rows)} drawings by {len({r[1] for r in rows})} people, {np.median(spent) * 1000:.0f} ms each\n')
print('|  | drawings | first | in 3 | first, ヘへ and リり as one | only this kana |\n| --- | ---: | ---: | ---: | ---: | ---: |')
one = lambda c: SAME.get(c, c)
for name, own in (('hiragana', kana.HIRAGANA), ('katakana', kana.KATAKANA)):
    q = [(c, [x for x, _ in f], a) for c, _, f, a in rows if c in own]
    share = lambda v: f'{100 * sum(v) / len(v):.1f}'
    print(f'| {name} | {len(q)} |', ' | '.join([share([c == f[0] for c, f, _ in q]), share([c in f[:3] for c, f, _ in q]), share([one(c) == one(f[0]) for c, f, _ in q]), share([c == x for c, _, x in q])]), '|')
if a.answers:
    a.answers.write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
