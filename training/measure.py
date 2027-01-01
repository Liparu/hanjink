"""Judge and menu of an exported network on drawings of known characters.

    python measure.py models/zh.onnx data/pen10.npz data/pen11.npz --part 1 --most 40000 --out zh-tuning.npz

Three kinds of rows: `right` (the drawing against its own character), `missing` (the same without one random stroke) and
`swap` (the drawing against a look-alike from pairs-<script>.txt). Every row keeps rank, margin, complete and the best other character.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from model import Samples
from train import SOURCES


def drop_stroke(p, new, mask, g, least=20.):
    """Take away one random stroke of at least `least` (of 255) while other ink remains -> new mask, was it possible."""
    stroke = new.long().cumsum(1) - 1
    n, m = len(p), int(stroke.max()) + 1
    step = torch.cat([p[:, 1:] - p[:, :-1], torch.zeros_like(p[:, :1])], 1).norm(dim=-1)
    joined = torch.cat([~new[:, 1:] & mask[:, 1:], torch.zeros_like(mask[:, :1])], 1)
    length = torch.zeros(n, m).scatter_add_(1, stroke, step * joined)
    ok = (length >= least) & ((length.sum(1, True) - length) > 40)
    r = (torch.rand(n, m, generator=g) * ok).argmax(1)
    return mask & (stroke != r[:, None]), ok.any(1)


def reverse(p, new, mask, random):
    """Half of the strokes drawn the other way round."""
    for q, first, n in zip(p, new, mask.sum(1).tolist()):
        at = [*torch.nonzero(first[:n])[:, 0].tolist(), n]
        for a, b in zip(at, at[1:]):
            if random.random() < .5:
                q[a:b] = q[a:b].flip(0)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('model', type=Path)
    a.add_argument('files', nargs='+', type=Path)
    a.add_argument('--part', type=int, default=1, help='1 tuning, 2 test')
    a.add_argument('--most', type=int, default=0, help='random choice of drawings per file; look-alikes always stay')
    a.add_argument('--pairs', type=Path, help='look-alikes, one group a line; pairs-<script>.txt if not given')
    a.add_argument('--reverse', action='store_true', help='draw half of the strokes the other way round')
    a.add_argument('--share', default='0/1', help='k/n: only every n-th drawing, to run side by side')
    a.add_argument('--data', type=Path, help='folder with <script>.json: leave out drawings of a source that writes the character in another national form')
    a.add_argument('--out', type=Path, required=True)
    a = a.parse_args()
    meta = json.loads(a.model.with_suffix('.json').read_text(encoding='utf-8'))
    chars, ix = meta['chars'], {c: i for i, c in enumerate(meta['chars'])}
    look = {}
    for line in (a.pairs or Path(__file__).with_name(f"pairs-{meta['script']}.txt")).read_text(encoding='utf-8').split('\n'):
        q = [c for c in line.split('#')[0].strip() if c in ix]
        for x in q:
            for y in q:
                if x != y:
                    look.setdefault(ix[x], set()).add(ix[y])
    import onnxruntime as ort          # only here: the helpers above also serve scripts that run without it
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    net = ort.InferenceSession(str(a.model), o, providers=['CPUExecutionProvider'])
    same = np.arange(len(chars))[:, None]
    for g in meta['alike']:
        q = [ix[c] for c in g if c in ix]
        if len(q) > same.shape[1]:
            same = np.concatenate([same, np.repeat(same[:, :1], len(q) - same.shape[1], 1)], 1)
        for i in q:
            same[i, :len(q)] = q
    other_form = {}
    if a.data:
        spec = json.loads((a.data / f"{meta['script']}.json").read_text(encoding='utf-8'))
        for name, text in spec.get('foreign', {}).items():
            for f in SOURCES[name][0]:
                other_form[f] = {ix[c] for c in text if c in ix}
    k, n = map(int, a.share.split('/'))
    rows = []
    for nf, f in enumerate(a.files):
        s = Samples(f)
        cls = np.array([ix.get(chr(c), -1) for c in s.char])
        cls[np.isin(cls, list(other_form.get(f.stem.removesuffix('-test'), ())))] = -1
        ok = np.nonzero((s.part == a.part) & (cls >= 0))[0]
        if a.most and len(ok) > a.most:
            r = np.random.RandomState(7).permutation(ok)[:a.most]
            ok = np.unique(np.r_[r, ok[np.isin(cls[ok], list(look))]])
        g, turner = torch.Generator().manual_seed(11 + k), random.Random(3 + k)
        for i in np.array_split(ok[k::n], max(1, len(ok[k::n]) // 8)):
            p, new, mask = s.get(torch.from_numpy(i))
            if a.reverse:
                reverse(p, new, mask, turner)
            less, can = drop_stroke(p, new, mask, g)
            c = cls[i]

            def run(m, j, e):
                m = m[j]
                stroke = np.where(m.numpy(), (new[j].long().cumsum(1) - 1).numpy(), -1)
                order = np.argsort(~m.numpy(), axis=1, kind='stable')
                return net.run(None, {'points': np.take_along_axis(p[j].numpy(), order[..., None], 1), 'stroke': np.take_along_axis(stroke, order, 1), 'expected': e})

            every = torch.arange(len(i))
            sc, other, margin, complete = run(mask, every, c)
            own = np.take_along_axis(sc, same[c], 1).max(1)
            rest = sc.copy()
            np.put_along_axis(rest, same[c], -1e9, 1)
            rank = (rest > own[:, None]).sum(1)
            w = s.writer[i] if s.writer is not None else np.full(len(i), -1)
            rows += zip(np.zeros(len(i), int), [nf] * len(i), w, c, c, rank, other, margin, complete)
            j = torch.nonzero(can)[:, 0]
            if len(j):
                _, other, margin, complete = run(less, j, c[j.numpy()])
                j = j.numpy()
                rows += zip(np.ones(len(j), int), [nf] * len(j), w[j], c[j], c[j], [-1] * len(j), other, margin, complete)
            q = [(x, y) for x, z in enumerate(c) for y in look.get(z, ())]
            if q:
                j, e = torch.tensor([x for x, _ in q]), np.array([y for _, y in q])
                _, other, margin, complete = run(mask, j, e)
                j = j.numpy()
                rows += zip(np.full(len(e), 2), [nf] * len(e), w[j], c[j], e, [-1] * len(e), other, margin, complete)
    r = np.array(rows, np.float64)
    np.savez(a.out, kind=r[:, 0].astype(np.int8), source=r[:, 1].astype(np.int8), writer=r[:, 2].astype(np.int32), written=r[:, 3].astype(np.int32), expected=r[:, 4].astype(np.int32),
             rank=r[:, 5].astype(np.int32), other=r[:, 6].astype(np.int32), margin=r[:, 7].astype(np.float32), complete=r[:, 8].astype(np.float32))
    q = r[r[:, 0] == 0, 5]
    print(a.model.name, len(q), 'drawings; first / 5 / 10:', ' '.join(f'{(q < t).mean() * 100:.2f}' for t in (1, 5, 10)), '%; swaps', int((r[:, 0] == 2).sum()))


if __name__ == '__main__':
    main()
