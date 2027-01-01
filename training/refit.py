"""Teach the characters that few drawings teach once more, on the finished network.

    python refit.py runs/all/state.pt zh-tw --data data --work runs/refit-zh-tw --out runs/all/refit.pt

In the long run every character is pushed away from all the drawings of the others in every step, and a character with some
thirty drawings is pulled towards its own only once in about two hundred steps. In the last part of the training 184 of the
8,434 characters of `zh-tw` that few drawings teach lost that balance: the network put them first on none of the tuning drawings,
while most of the others did well. Here the trunk and the characters with many drawings stay as they
are; only the rows of the characters with few drawings in `cls` are learned again, from the vectors of the trunk, with every
such character seen equally often and with an optimizer of a longer memory. The judge of missing strokes (`sign`) was not
affected and stays.

Three steps, each kept in --work: the drawings chosen, their vectors, and the new rows.
"""
import argparse
import json
from pathlib import Path

import numba
import numpy as np
import torch
import torch.nn.functional as F

from model import PER_CLASS, Net, Samples, paint
from train import SOURCES


def choose(a, chars):
    """Up to `--each` training drawings of every character with few drawings, and `--other` of every one with many."""
    r = np.random.RandomState(1)
    files = [(f, s, v[2]) for s, v in SOURCES.items() if a.script in v[3] for f in v[0]]
    at = {ord(c): i for i, c in enumerate(chars)}
    parts, count = [], np.zeros(len(chars), int)
    for f, source, strength in files:
        s = Samples(a.data / f'{f}.npz')
        c = np.array([at.get(int(x), -1) for x in s.char])
        i = np.nonzero((s.part == 0) & (c >= 0))[0]
        if source not in ('template', 'composed-' + a.script):
            count += np.bincount(c[i], minlength=len(chars))
        i = r.permutation(i)
        o = np.argsort(c[i], kind='stable')                              # the first `each` of every character, at random
        i = i[o]
        nth = np.arange(len(i)) - np.searchsorted(c[i], c[i])
        i = np.sort(i[nth < a.each])
        p, new, mask = s.get(torch.from_numpy(i))
        n = s.n[torch.from_numpy(i)].numpy()
        parts.append((p[mask].to(torch.uint8).numpy(), new[mask].numpy(), n, s.char[i], np.full(len(i), strength, np.float32), np.full(len(i), list(SOURCES).index(source), np.int8), r.rand(len(i))))
        print(f, len(i), flush=True)
    xy, new, n, char, strength, source, u = map(np.concatenate, zip(*parts))
    c = np.array([at[int(x)] for x in char])
    few = (count < a.few) & (count > 0)
    o = np.lexsort((u, c))
    nth = np.empty(len(c), int)
    nth[o] = np.arange(len(c)) - np.searchsorted(c[o], c[o])
    keep = nth < np.where(few[c], a.each, a.other)
    np.savez(a.work / 'chosen.npz', xy=xy[np.repeat(keep, n)], new=np.packbits(new[np.repeat(keep, n)]), n=n[keep], char=char[keep], part=np.zeros(keep.sum(), np.int8),
             cls=c[keep], strength=strength[keep], source=source[keep], few=few, count=count)
    print(f'{keep.sum()} drawings; {few.sum()} characters with few drawings', flush=True)


@torch.no_grad()
def vectors(a, net):
    """The first vector of the trunk for every chosen drawing, varied as little as at the end of the training."""
    z, s, g = np.load(a.work / 'chosen.npz'), Samples(a.work / 'chosen.npz'), torch.Generator().manual_seed(1)
    strength, out = torch.from_numpy(z['strength']) * .4, []
    for k, i in enumerate(torch.arange(len(s.n)).split(48)):
        x, _ = paint(s, i, strength[i], False, g)
        x = (x * 127 + 128).round().sub_(128).div_(127)
        y = net.s3(net.s2(net.stem(x.to(memory_format=torch.channels_last))))
        out.append(net.vec(net.s4(y)).half())
        if k % 500 == 0:
            print(f'{k * 48} of {len(s.n)}', flush=True)
    np.save(a.work / 'vectors.npy', torch.cat(out).numpy())


def scores(a, w, b, v, c, few):
    """Which characters to teach again: those that are first on fewer than `--least` of their own training drawings. And what
    the rows that stay add to the loss: it is the same in every step, so once is enough."""
    n, size = len(few), 256
    right = torch.cat([(v[i].float() @ w.T + b).argmax(1) == c[i] for i in torch.arange(len(c)).split(size)])
    share = torch.bincount(c, right.float(), n) / torch.bincount(c, minlength=n).clamp_min(1)
    again = few & (share < a.least)
    print(f'{int(few.sum())} characters with few drawings; first on their own training drawings: never {int((few & (share == 0)).sum())}, below a half {int((few & (share < .5)).sum())}, below {a.least:.0%} {int(again.sum())}', flush=True)
    rest, sum_, own = [], [], []
    for i in torch.arange(len(c)).split(size):
        lo = v[i].float() @ w.T + b
        own.append(lo.gather(1, c[i][:, None])[:, 0])                    # the score of the own character where its row stays
        lo = lo[:, ~again]
        rest.append(lo.logsumexp(1))
        sum_.append(lo.sum(1))
    return again, torch.cat(rest), torch.cat(sum_), torch.cat(own)


def fit(a, w, b, v, c, source, again, rest, sum_, own):
    """New rows for the characters `again`; the others stay and only compete. Every source has the weight that it had in the
    training, so that the common characters keep their right of way."""
    n = len(again)
    row = torch.full((n,), -1)
    row[again] = torch.arange(int(again.sum()))
    share = torch.tensor([SOURCES[s][1] for s in SOURCES])
    mine, other = torch.nonzero(again[c])[:, 0], torch.nonzero(~again[c])[:, 0]
    many = torch.bincount(source, minlength=len(share)).clamp_min(1)
    chance = (share / many)[source[other]].double().cumsum(0)
    part = a.part * float(share[list(SOURCES).index('image')] / share[source.unique()].sum() * again.sum() / n)
    k = a.batch // 4                                                     # a quarter of a batch for them, but with the weight they had in the training
    weight = torch.cat([torch.full((k,), part / k), torch.full((a.batch - k,), (1 - part) / (a.batch - k))])
    g = torch.Generator().manual_seed(1)
    nw, nb = w[again].clone().requires_grad_(), b[again].clone().requires_grad_()
    opt = torch.optim.Adam([nw, nb], lr=a.lr, betas=(.9, .999))
    for step in range(a.steps):
        for q in opt.param_groups:
            q['lr'] = a.lr * (1 - step / a.steps)
        i = torch.cat([mine[torch.randint(len(mine), (k,), generator=g)],
                       other[torch.searchsorted(chance, torch.rand(a.batch - k, dtype=torch.double, generator=g) * chance[-1]).clamp_max(len(other) - 1)]])
        lo = v[i].float() @ nw.T + nb
        r = row[c[i]]
        own_ = torch.where(r >= 0, lo.gather(1, r.clamp_min(0)[:, None])[:, 0], own[i])
        all_ = torch.cat([rest[i][:, None], lo], 1).logsumexp(1)
        loss = ((all_ - .9 * own_ - .1 * (sum_[i] + lo.sum(1)) / n) * weight).sum()          # cross entropy with label smoothing .1, as in the training
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 1000 == 0 or step == a.steps - 1:
            print(f'step {step}/{a.steps}  {loss.item():.4f}', flush=True)
    w, b = w.clone(), b.clone()
    w[again], b[again] = nw.detach(), nb.detach()
    return w, b


def load(a):
    z = np.load(a.work / 'chosen.npz')
    return torch.from_numpy(np.load(a.work / 'vectors.npy')), torch.from_numpy(z['cls']).long(), torch.from_numpy(z['source']).long(), torch.from_numpy(z['few'])


def main():
    a = argparse.ArgumentParser()
    a.add_argument('state')
    a.add_argument('script')
    a.add_argument('--data', type=Path, default=Path('data'))
    a.add_argument('--work', type=Path, required=True)
    a.add_argument('--out', type=Path)
    a.add_argument('--few', type=int, default=50, help='a character with fewer training drawings is taught again')
    a.add_argument('--each', type=int, default=24)
    a.add_argument('--other', type=int, default=14)
    a.add_argument('--part', type=float, default=.4, help='weight of the drawings of the characters taught again; 1: as in the training')
    a.add_argument('--least', type=float, default=.9, help='teach again what is first on fewer of its own training drawings')
    a.add_argument('--steps', type=int, default=4000)
    a.add_argument('--batch', type=int, default=1024)
    a.add_argument('--lr', type=float, default=5e-3)
    a.add_argument('--threads', type=int, default=4)
    a = a.parse_args()
    torch.set_num_threads(a.threads)
    numba.set_num_threads(min(a.threads, numba.config.NUMBA_NUM_THREADS))
    a.work.mkdir(parents=True, exist_ok=True)
    chars = json.loads((a.data / f'{a.script}.json').read_text(encoding='utf-8'))['chars']
    if not (a.work / 'chosen.npz').exists():
        choose(a, chars)
    z = torch.load(a.state, map_location='cpu', weights_only=True, mmap=True)
    at = {c: i for i, c in enumerate(z['classes'])}
    pick = torch.tensor([at[f'{a.script}:{c}'] for c in chars])
    if not (a.work / 'vectors.npy').exists():
        net = Net(1)
        net.load_state_dict({k: (v[:1] if k in PER_CLASS else v).float() if v.is_floating_point() else v for k, v in z['ema'].items()})
        vectors(a, net.eval())
    if a.out:
        w, b = z['ema']['cls.weight'][pick].float(), z['ema']['cls.bias'][pick].float()
        v, c, source, few = load(a)
        w, b = fit(a, w, b, v, c, source, *scores(a, w, b, v, c, few))
        ema = {k: v.clone() for k, v in z['ema'].items()}
        ema['cls.weight'][pick], ema['cls.bias'][pick] = w, b
        torch.save({'ema': ema, 'classes': z['classes'], 'step': z['step']}, a.out)
        print(a.out)


if __name__ == '__main__':
    main()
