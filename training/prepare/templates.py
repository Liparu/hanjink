"""Printed models of the strokes: Make Me a Hanzi (graphics.txt) and KanjiVG -> data/template.npz and data/kanjivg.npz.

    python prepare/templates.py data --hanzi graphics.txt --kanjivg kanjivg.xml.gz
"""
import argparse
import json
from pathlib import Path

from common import TRAIN, hanzi, kanjivg, save

a = argparse.ArgumentParser()
a.add_argument('data', type=Path)
a.add_argument('--hanzi', required=True)
a.add_argument('--kanjivg', required=True)
a = a.parse_args()
h, k = hanzi(a.hanzi), kanjivg(a.kanjivg)
save(a.data / 'template.npz', [(c, s, TRAIN, -1) for c, s in sorted(h.items())] + [(c, s, TRAIN, -1) for c, (s, _) in sorted(k.items()) if c not in h and '\u4e00' <= c <= '\u9fff'])
ja = json.loads((a.data / 'ja.json').read_text(encoding='utf-8'))['chars']
save(a.data / 'kanjivg.npz', [(c, k[c][0], TRAIN, -1) for c in ja if c in k and not '\u3040' <= c <= '\u30ff'])
