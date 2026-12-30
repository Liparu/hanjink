"""CASIA OLHWDB1.0-1.2 (.pot files in their zips) -> one file of drawings. The last writers of the training zip are for tuning.

    python prepare/pen.py data/pen11.npz --tune 20 OLHWDB1.1trn_pot.zip
    python prepare/pen.py data/pen11-test.npz --part 2 OLHWDB1.1tst_pot.zip
"""
import argparse
import zipfile

import numba
import numpy as np

from common import MOST, TEST, TRAIN, TUNE, simplify


@numba.njit
def read(b, xy, new, at, tag):
    """All characters of one writer: shrinks each to 0..255 and keeps the points that matter."""
    i = count = p = 0
    x, y, first = np.zeros(20000), np.zeros(20000), np.zeros(20000, np.bool_)
    while i + 8 <= len(b):
        size = int(b[i]) | int(b[i + 1]) << 8
        if size < 8:
            break
        n, begin = 0, True
        for q in range(i + 8, min(i + size, len(b)) - 3, 4):
            px, py = int(b[q]) | int(b[q + 1]) << 8, int(b[q + 2]) | int(b[q + 3]) << 8
            px -= 65536 * (px >= 32768)
            py -= 65536 * (py >= 32768)
            if px == -1 and py == 0:
                begin = True
                continue
            if px == -1 and py == -1 or n >= 20000:
                break
            x[n], y[n], first[n], begin = px, py, begin, False
            n += 1
        if n:
            x0, y0 = x[:n].min(), y[:n].min()
            m = max(x[:n].max() - x0, y[:n].max() - y0, 1.)
            for q in range(n):
                x[q], y[q] = (x[q] - x0) * 255 / m, (y[q] - y0) * 255 / m
            eps = 1.2
            while True:
                keep = np.zeros(n, np.bool_)
                s = 0
                while s < n:
                    e = s + 1
                    while e < n and not first[e]:
                        e += 1
                    simplify(x[s:e], y[s:e], eps, keep[s:e])
                    s = e
                if keep.sum() <= MOST or eps > 60:
                    break
                eps *= 1.4
            k = 0
            for q in range(n):
                if keep[q] and k < MOST:
                    xy[p + k, 0], xy[p + k, 1], new[p + k] = int(x[q] + .5), int(y[q] + .5), first[q]
                    k += 1
            p += k
            tag[count] = int(b[i + 3]) << 8 | int(b[i + 2])
            count += 1
            at[count] = p
        i += size
    return count, p


def character(t):
    """Tags are GBK with swapped bytes."""
    try:
        s = (bytes([t >> 8, t & 255]) if t >> 8 else bytes([t & 255])).decode('gbk')
    except UnicodeDecodeError:
        return 0
    return ord(s) if len(s) == 1 else 0


def main():
    a = argparse.ArgumentParser()
    a.add_argument('out')
    a.add_argument('zips', nargs='+')
    a.add_argument('--tune', type=int, default=0, help='number of the last writers kept for tuning')
    a.add_argument('--part', type=int, default=TRAIN)
    a = a.parse_args()
    files = [(z, n) for z in map(zipfile.ZipFile, a.zips) for n in sorted(z.namelist()) if n.lower().endswith('.pot')]
    xy, new, n, char, part, writer = [], [], [], [], [], []
    for w, (z, name) in enumerate(files):
        b = np.frombuffer(z.read(name), np.uint8)
        x, m, at, tag = np.zeros((len(b) // 4 + 20, 2), np.uint8), np.zeros(len(b) // 4 + 20, np.bool_), np.zeros(len(b) // 12 + 10, np.int64), np.zeros(len(b) // 12 + 10, np.int32)
        count, p = read(b, x, m, at, tag)
        xy.append(x[:p])
        new.append(m[:p])
        n.append(np.diff(at[:count + 1]).astype(np.uint8))
        u, inv = np.unique(tag[:count], return_inverse=True)
        char.append(np.array([character(int(t)) for t in u], np.int32)[inv])
        part.append(np.full(count, TUNE if a.part != TEST and w >= len(files) - a.tune else a.part, np.int8))
        writer.append(np.full(count, w, np.int32))
    xy, new, n, char, part, writer = map(np.concatenate, (xy, new, n, char, part, writer))
    np.savez(a.out, xy=xy, new=np.packbits(new), n=n, char=char, part=part, writer=writer)
    print(f'{a.out}: {len(n)} drawings of {len(np.unique(char))} characters by {len(files)} writers; training/tuning/test', np.bincount(part, minlength=3).tolist())


if __name__ == '__main__':
    main()
