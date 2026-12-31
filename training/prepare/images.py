"""Traditional Chinese Handwriting Dataset (300 x 300 pictures, several-part zip) -> drawings.

    python prepare/images.py data/image-tw.npz data/image-tw-test.npz all_data.zip.001 all_data.zip.002 ... --jobs 4

The set does not say who wrote what. Drawings are divided by their number in the file name: 36-38 tuning, 42-46 test, the
numbers beside them and exact copies are left out. A writer may still be on both sides, so results on it are optimistic.
"""
import argparse
import hashlib
import io
import multiprocessing
import os
import zipfile

import numpy as np
from PIL import Image

from common import TEST, TRAIN, TUNE, pack, save
from trace import smooth, strokes

TUNING, TESTING, BETWEEN = {36, 37, 38}, {42, 43, 44, 45, 46}, {35, 39, 41, 47}


class Volumes(io.RawIOBase):
    """The parts of a divided zip read as one file."""

    def __init__(self, paths):
        self.f = [open(p, 'rb') for p in paths]
        self.start = np.cumsum([0] + [os.path.getsize(p) for p in paths]).tolist()
        self.at = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, a, whence=0):
        self.at = [0, self.at, self.start[-1]][whence] + a
        return self.at

    def readinto(self, b):
        n, m = 0, memoryview(b)
        while n < len(b) and self.at < self.start[-1]:
            i = max(k for k in range(len(self.f)) if self.start[k] <= self.at)
            self.f[i].seek(self.at - self.start[i])
            r = self.f[i].readinto(m[n:n + self.start[i + 1] - self.at])
            if not r:
                break
            n += r
            self.at += r
        return n


def archive(paths):
    return zipfile.ZipFile(io.BufferedReader(Volumes(paths), 1 << 20))


def work(job):
    paths, names = job
    z = archive(paths)
    out = []
    for name, c, k in names:
        ink = np.asarray(Image.open(io.BytesIO(z.read(name))).convert('L')) < 128
        lines = strokes(ink)
        if lines:
            y, x = np.nonzero(ink)
            size = max(np.ptp(x), np.ptp(y), 1)
            same = hashlib.md5(np.packbits(ink[y.min():y.max() + 1, x.min():x.max() + 1]).tobytes()).digest()
            out.append((c, k, pack([smooth(p) for p in lines], max(1.2, .7 * 255 / size)), same))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('out')
    a.add_argument('test')
    a.add_argument('parts', nargs='+')
    a.add_argument('--jobs', type=int, default=4)
    a = a.parse_args()
    names = []
    for i in archive(a.parts).infolist():
        if not i.is_dir():
            try:                                                         # names are Big5: 靜_12.png
                c, k = i.filename.encode('cp437').decode('big5').split('/')[-1].rsplit('_', 1)
            except (UnicodeDecodeError, UnicodeEncodeError, ValueError):
                continue
            if len(c) == 1:
                names.append((i.filename, c, int(k.split('.')[0])))
    jobs = [(a.parts, names[i:i + 1500]) for i in range(0, len(names), 1500)]
    learn, test, seen = [], [], set()
    with multiprocessing.Pool(a.jobs) as pool:
        for n, r in enumerate(pool.imap(work, jobs)):
            for c, k, drawing, same in r:
                if same in seen or k in BETWEEN:
                    continue
                seen.add(same)
                (test if k in TESTING else learn).append((c, drawing, TEST if k in TESTING else TUNE if k in TUNING else TRAIN, -1))
            if n % 40 == 39:
                print(n + 1, 'of', len(jobs), flush=True)
    save(a.out, learn)
    save(a.test, test)


if __name__ == '__main__':
    main()
