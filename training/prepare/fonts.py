"""Open handwriting fonts (Google Fonts, OFL) -> drawings of the Japanese characters. Kana go to their own file, which kana.py uses.

    python prepare/fonts.py data fonts/*.ttf

Used: Darumadrop One, Hachi Maru Pop, Kiwi Maru, Klee One, New Tegomin, Slackside One, Yomogi, Yusei Magic, Zen Kurenaido, and of
the brush fonts Yuji Boku, Mai and Syuku only the kana (their kanji leave blots when traced).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import TRAIN, pack, save
from trace import smooth, strokes

data, fonts = Path(sys.argv[1]), sorted(sys.argv[2:])
chars = json.loads((data / 'ja.json').read_text(encoding='utf-8'))['chars']
kanji, kana = [], []
for w, path in enumerate(fonts):
    font = ImageFont.truetype(path, 220)
    none = bytes(font.getmask('\U0010fffd'))
    for c in chars:
        is_kana = '\u3040' <= c <= '\u30ff'
        if not is_kana and 'Yuji' in path:
            continue
        m = font.getmask(c)
        if not m.size[0] or bytes(m) == none:
            continue
        im = Image.new('L', (330, 330))
        ImageDraw.Draw(im).text((40, 20), c, fill=255, font=font)
        lines = strokes(np.asarray(im) > 127)
        if lines:
            (kana if is_kana else kanji).append((c, pack([smooth(p) for p in lines]), TRAIN, w))
    print(Path(path).name, flush=True)
save(data / 'font-ja.npz', kanji)
save(data / 'font-kana.npz', kana)
