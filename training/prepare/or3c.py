"""HIT-OR3C (online, on a drawing tablet) -> two files of drawings. Of the 122 people who wrote single characters every
eleventh is for tuning, the one after it for the test. The 20 people who wrote running text never teach: tuning and test.

    python prepare/or3c.py character data/tablet.npz data/tablet-test.npz
    python prepare/or3c.py document data/text.npz data/text-test.npz

A file N_vectors: number of characters (4 bytes), size of each in bytes (2 bytes), then for each the number of strokes, the
points of every stroke, and all points as x, y (one byte each). `labels`: number (2 bytes), bytes per label (1), labels in GB2312.
"""
import sys
from pathlib import Path

import numpy as np

from common import TEST, TRAIN, TUNE, pack, save


def labels(f):
    b = f.read_bytes()
    n = int.from_bytes(b[:2], 'little')
    return [b[3 + 2 * i:5 + 2 * i].rstrip(b'\0').decode('gb2312', 'replace') for i in range(n)]


def drawings(f, label):
    b = np.fromfile(f, np.uint8)
    n = int.from_bytes(b[:4].tobytes(), 'little')
    size = b[4:4 + 2 * n].view('<u2').astype(int)
    at = 4 + 2 * n + np.r_[0, np.cumsum(size)]
    assert n == len(label) and at[-1] == len(b), f
    for i in range(n):
        q = b[at[i]:at[i + 1]]
        if len(q) < 4 or len(label[i]) != 1 or not '\u3400' <= label[i] <= '\u9fff':
            continue
        k = q[1:1 + q[0]].astype(int)
        xy = q[1 + q[0]:]
        if k.sum() and len(xy) == 2 * k.sum():
            yield label[i], pack(np.split(xy.reshape(-1, 2), np.cumsum(k)[:-1]))


def main():
    folder = Path(sys.argv[1])
    out = {False: [], True: []}
    if (folder / 'labels').exists():
        label = labels(folder / 'labels')
        for f in folder.glob('*_vectors'):
            who = int(f.name.split('_')[0])
            part = TUNE if who % 11 == 5 else TEST if who % 11 == 6 else TRAIN
            out[part == TEST] += [(c, d, part, who) for c, d in drawings(f, label)]
    else:
        for g in folder.iterdir():
            for f in g.glob('*_vectors'):
                who = 10 * int(g.name) + int(f.name.split('_')[0])
                part = TUNE if int(g.name) <= 5 else TEST
                out[part == TEST] += [(c, d, part, who) for c, d in drawings(f, labels(g / 'labels'))]
    save(sys.argv[2], out[False])
    save(sys.argv[3], out[True])


if __name__ == '__main__':
    main()
