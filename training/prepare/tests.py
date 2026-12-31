"""Real strokes for measuring Japanese: kana by 20 people (Omniglot), kanji by three (Tegaki). They never teach.

    python prepare/tests.py data --omniglot strokes_background.zip --tegaki tegaki-master.zip

Three of the twenty people (2, 10, 14) serve for tuning the judge, the other seventeen for the test.
"""
import argparse
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

from common import TEST, TUNE, save

HIRAGANA = 'あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん'
KATAKANA = ''.join(chr(ord(c) + 96) for c in HIRAGANA)
FOLDERS = {'hiragana': dict(zip([*range(1, 45), 47, 48], HIRAGANA)), 'katakana': dict(zip([*range(1, 44), 46, 47], KATAKANA.replace('ケ', '')))}


def dots(strokes):
    """A tap becomes a short line."""
    strokes = [np.asarray(s, float) for s in strokes if len(s)]
    k = np.ptp(np.concatenate(strokes), axis=0).max()
    return [s if np.ptp(s, axis=0).max() > .02 * k else s.mean(0) + np.linspace(-.012, .012, 2)[:, None] * k for s in strokes]


def tegaki(data, name=''):
    assert b'<!ENTITY' not in data
    for e in ET.fromstring(data).iter('character'):
        c = (e.findtext('utf8') or (chr(int(name)) if name.isdigit() else '')).strip()
        s = [[(float(p.get('x')), float(p.get('y'))) for p in q.iter('point')] for q in e.iter('stroke')]
        if len(c) == 1 and any(s):
            yield c, dots(s), TEST, 0


a = argparse.ArgumentParser()
a.add_argument('data', type=Path)
a.add_argument('--omniglot', required=True)
a.add_argument('--tegaki', required=True)
a = a.parse_args()
z, out = zipfile.ZipFile(a.omniglot), []
for folder, chars in FOLDERS.items():
    for k, c in chars.items():
        for n in sorted(n for n in z.namelist() if f'({folder})/character{k:02d}/' in n and n.endswith('.txt')):
            strokes, now, who = [], [], int(n[-6:-4])
            for line in z.read(n).decode().splitlines():
                if line == 'BREAK':
                    strokes.append(now)
                    now = []
                elif line and line != 'START':
                    x, y, _ = line.split(',')
                    now.append((float(x), -float(y)))
            out.append((c, dots(strokes + [now]), TUNE if who in (2, 10, 14) else TEST, who))
save(a.data / 'omniglot-kana.npz', out)
z = zipfile.ZipFile(a.tegaki)
save(a.data / 'tomoe-ja.npz', list(tegaki(z.read(next(n for n in z.namelist() if n.endswith('train/japanese/handwriting-ja.xml'))))))
for who in ('native', 'learner'):
    m = [(n, re.search(rf'tegaki-lab/data/\w+/japanese-{who}1/s\d/(\d+)\.xml$', n)) for n in z.namelist()]
    save(a.data / f'tegaki-{who}.npz', [d for n, q in m if q for d in tegaki(z.read(n), q[1])])
