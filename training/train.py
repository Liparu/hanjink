"""Train one network for one or several scripts: a shared trunk, and for every script its own characters. The Japanese 直 and
the Chinese 直 are two classes, and a drawing competes only among the characters of its own script. A drawing teaches every
script that has its character: a 人 of one writer serves three times.

    python train.py zh,zh-tw,ja --data data --out runs/all --steps 100000

The processor prepares the batches (choice, variation, drawing) in its own thread, the card only learns. A run saves its
state every 5,000 steps and at the end; the same command continues it. `--stop K` ends the run at step K, to train in parts.
"""
import argparse
import json
import math
import queue
import threading
import time
from pathlib import Path

import numba
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import PER_CLASS, SIZE, Net, Samples, paint

# source of drawings: files, share of a batch, strength of the variation, scripts it teaches
SOURCES = {
    'pen': (['pen10', 'pen10b', 'pen11', 'pen12'], .50, .8, ('zh', 'zh-tw', 'ja')),
    'tablet': (['tablet'], .12, .9, ('zh', 'zh-tw', 'ja')),
    'image': (['image-tw'], .17, 1.2, ('zh', 'zh-tw', 'ja')),
    'template': (['template'], .035, 2., ('zh', 'zh-tw')),
    'kanjivg': (['kanjivg'], .015, 2., ('ja',)),
    'composed-zh': (['composed-zh'], .01, 1.5, ('zh',)),
    'composed-zh-tw': (['composed-zh-tw'], .01, 1.5, ('zh-tw',)),
    'composed-ja': (['composed-ja'], .07, 1.1, ('ja',)),
    'font': (['font-ja'], .03, 1.6, ('ja',)),
    'kana': (['kana'], .07, 1.5, ('ja',)),
}
WEIGHT = {'zh': .4, 'zh-tw': .3, 'ja': .3}                               # of the scripts in the loss
CHECK = {'zh': ['text'], 'ja': ['omniglot-kana']}                                        # tuning drawings that never teach


class Scripts:
    """The characters of the trained scripts, one class for each character of each script. From data/<script>.json:
    `alike`: characters drawn the same way (ロ and 口); `foreign`: characters that a source writes in another national form,
    so they teach the menu, but not the judge."""

    def __init__(self, folder, names):
        self.names, self.classes, self.at, self.index, self.foreign, groups = names, [], [], [], [], []
        for name in names:
            d = json.loads((folder / f'{name}.json').read_text(encoding='utf-8'))
            at = len(self.classes)
            ix = {ord(c): at + i for i, c in enumerate(d['chars'])}
            self.classes += [f'{name}:{c}' for c in d['chars']]
            self.at.append((at, len(self.classes)))
            self.index.append(ix)
            self.foreign.append({s: {ix[ord(c)] for c in t if ord(c) in ix} for s, t in d.get('foreign', {}).items()})
            groups += [[ix[ord(c)] for c in g if ord(c) in ix] for g in d.get('alike', [])]
        n, k = len(self.classes), max([len(g) for g in groups] + [1])
        self.alike = torch.arange(n)[:, None].repeat(1, k)
        self.n_alike = torch.ones(n, dtype=torch.long)
        for q in groups:
            for i in q:
                self.alike[i] = torch.tensor((q + [i] * k)[:k])
                self.n_alike[i] = len(q)

    def label(self, source, char, taught):
        """Code points -> class in every script (-1: the script lacks it), and whether it teaches the judge there."""
        u, inv = np.unique(char, return_inverse=True)
        c = np.array([[ix.get(int(x), -1) if n in taught else -1 for n, ix in zip(self.names, self.index)] for x in u]).reshape(len(u), -1)
        t = np.array([[i >= 0 and i not in f.get(source, ()) for i, f in zip(row, self.foreign)] for row in c]).reshape(len(u), -1)
        return torch.from_numpy(c[inv]), torch.from_numpy(t[inv])

    def any_alike(self, c, g):
        """Drawings of ロ serve as 口 just as well."""
        i = c.clamp_min(0)
        return torch.where(c < 0, c, self.alike[i, (torch.rand(c.shape, generator=g) * self.n_alike[i]).long()])


class Source:
    """The training and tuning drawings of one source."""

    def __init__(self, name, files, share, strength, taught, scripts, load):
        self.name, self.names, self.share, self.strength = name, files, share, strength
        self.files = [load(f) for f in files]
        self.cls, self.teaches = zip(*[scripts.label(name, s.char, taught) for s in self.files])
        take = lambda k: [torch.from_numpy(np.nonzero((s.part == k) & (c >= 0).any(1).numpy())[0]) for s, c in zip(self.files, self.cls)]
        train, self.dev = take(0), take(1)
        self.file = torch.cat([torch.full((len(t),), i, dtype=torch.int8) for i, t in enumerate(train)])
        self.train = torch.cat(train).to(torch.int32)

    def batch(self, n, g):
        """-> which file, which drawing in it, class in every script, does it teach the judge there"""
        j = torch.randint(len(self.train), (n,), generator=g)
        f, i = self.file[j], self.train[j].long()
        cls, teaches = torch.empty(n, self.cls[0].shape[1], dtype=torch.long), torch.empty(n, self.cls[0].shape[1], dtype=torch.bool)
        for k in range(len(self.files)):
            q = f == k
            cls[q], teaches[q] = self.cls[k][i[q]], self.teaches[k][i[q]]
        return f, i, cls, teaches


def batches(out, begin, end, steps, parts, size, drop_share, scripts, sources, g):
    """Pictures of `size` drawings and of some of them without one stroke; class of every drawing in every script; whose
    drawing lacks a stroke and whether that was possible; does the drawing teach the judge."""
    try:
        files = [f for s in sources for f in s.files]
        many = int(size * drop_share)
        ends = torch.tensor([s.share for s in sources]).cumsum(0)
        for k_ in range(begin * parts, end * parts):
            calm = 1 - .6 * max(0., (k_ / parts / steps - .85) / .15)        # near the end the drawings are varied less and less: closer to real ones
            shift = torch.rand(1, generator=g)                           # so that small shares get their part too
            n = torch.diff((ends * size + shift).floor().long(), prepend=torch.zeros(1, dtype=torch.long))
            n[-1] += size - n.sum()
            f, i, cls, teaches, strength, base = [], [], [], [], [], 0
            for s, k in zip(sources, n.tolist()):
                a, b, c, t = s.batch(k, g)
                f.append(a.long() + base)
                i.append(b)
                cls.append(c)
                teaches.append(t)
                strength.append(torch.full((k,), s.strength))
                base += len(s.files)
            f, i, cls, teaches, strength = map(torch.cat, (f, i, cls, teaches, strength))
            r = torch.randperm(size, generator=g)[:many]
            f, i, strength = torch.cat([f, f[r]]), torch.cat([i, i[r]]), torch.cat([strength, strength[r]])
            less = torch.arange(size + many) >= size
            x, ok = torch.empty(size + many, 3, SIZE, SIZE, dtype=torch.uint8), torch.ones(size + many, dtype=torch.bool)
            for k in f.unique().tolist():
                for part in (False, True):
                    q = torch.nonzero((f == k) & (less == part))[:, 0]
                    if len(q):
                        y, ok[q] = paint(files[k], i[q], strength[q] * calm, part, g)
                        x[q] = (y * 127 + 128).round().to(torch.uint8)
            out.put((x, scripts.any_alike(cls, g), r, ok[size:], teaches))
    except Exception as e:
        out.put(e)
        raise


@torch.no_grad()
def check(net, samples, cls, take, scripts, at, dev, most=20000, turn=False):
    """Tuning drawings of one script: the right character first / within 5 / within 10, and, where 1, 2, 5 % of right
    drawings are questioned, how many drawings without one stroke and how many look-alikes are caught."""
    g = torch.Generator().manual_seed(5)
    take = take[torch.randperm(len(take), generator=g)[:most]]
    alike = scripts.alike.to(dev)
    rank, right, less_, twin = [], [], [], []
    for i in take.split(512):
        c = cls[i].to(dev)
        less, ok = paint(samples, i, None, True, g, turn)
        x = torch.cat([paint(samples, i, None, False, g, turn)[0], less]).to(dev, memory_format=torch.channels_last)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
            v, u = net(x)
        n = len(i)
        lo = F.linear(v[:n].float(), net.cls.weight[at[0]:at[1]], net.cls.bias[at[0]:at[1]])
        own = lo.gather(1, alike[c] - at[0]).amax(1)
        rest = lo.scatter(1, alike[c] - at[0], -1e4)
        u = u.float()
        rank.append((rest > own[:, None]).sum(1))
        right.append(net.fits(u[:n], alike[c]).amax(1))
        less_.append(net.fits(u[n:], alike[c]).amax(1)[ok.to(dev)])
        twin.append(net.fits(u[:n], rest.argmax(1) + at[0]))
    rank, right, less_, twin = map(torch.cat, (rank, right, less_, twin))
    q = [right.quantile(f) for f in (.01, .02, .05)]
    pct = lambda x: round(x.float().mean().item() * 100, 2)
    return {'first/5/10': [pct(rank < k) for k in (1, 5, 10)], 'stroke missing': [pct(less_ < t) for t in q], 'look-alike': [pct(twin < t) for t in q]}


def carry_over(net, start, classes, dev, g):
    """Weights of another network: a character keeps its own, or takes those of the same character in another script; the
    rest begins near the average."""
    z = torch.load(start, map_location=dev, weights_only=True)
    old = {c: i for i, c in enumerate(z['classes'])}
    find = lambda c: next((old[k] for k in (c, 'zh:' + c.split(':')[1], 'zh-tw:' + c.split(':')[1]) if k in old), -1)
    there = torch.tensor([find(c) for c in classes], device=dev)
    here = there >= 0
    sd = net.state_dict()
    for k, v in z['ema'].items():
        if k in PER_CLASS:
            v = v.to(sd[k].dtype)
            sd[k][here] = v[there[here]]
            noise = .3 * v.std(0, keepdim=True) * torch.randn(int((~here).sum()), *v.shape[1:], device=dev, generator=g) if v.dim() > 1 else 0
            sd[k][~here] = v.mean(0, True) + noise
        else:
            sd[k].copy_(v)
    print(f'from {start}: {int(here.sum())} known characters, {int((~here).sum())} new', flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('scripts', help='one or several of ' + ', '.join(WEIGHT))
    a.add_argument('--data', default='data', type=Path)
    a.add_argument('--out', required=True, type=Path)
    a.add_argument('--start', help='state.pt of another network to begin from')
    a.add_argument('--steps', type=int, default=100000)
    a.add_argument('--stop', type=int, default=0)
    a.add_argument('--begin', type=int, default=-1, help='refuse to run unless the saved state is at this step')
    a.add_argument('--batch', type=int, default=448)
    a.add_argument('--parts', type=int, default=2, help='the card takes a batch in so many parts: less memory')
    a.add_argument('--lr', type=float, default=1.5e-3)
    a.add_argument('--warm', type=float, default=.03)
    a.add_argument('--drop-share', type=float, default=.5)
    a.add_argument('--card-gb', type=float, default=0, help='most card memory to take')
    a = a.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
    if dev == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision('high')
        if a.card_gb:
            torch.cuda.set_per_process_memory_fraction(min(1., a.card_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *x: print(*x, flush=True)

    names = a.scripts.split(',')
    scripts = Scripts(a.data, names)
    classes = scripts.classes
    C = len(classes)
    files = {}
    load = lambda f: files.setdefault(f, None) or files.update({f: Samples(a.data / f'{f}.npz')}) or files[f]
    sources = [Source(k, *v, scripts, load) for k, v in SOURCES.items() if set(v[3]) & set(names)]
    total = sum(s.share for s in sources)
    for s in sources:
        s.share /= total
    tests = [Source(f, [f], 0, 0, (n,), scripts, load) for n in names for f in CHECK.get(n, [])]
    log(f'{a.scripts}: {C} characters on {dev};', ', '.join(f'{s.name} {len(s.train)} ({s.share:.1%})' for s in sources), f'; read in {time.time() - t0:.0f} s')

    torch.manual_seed(1)
    g = torch.Generator().manual_seed(1)
    gd = torch.Generator(dev).manual_seed(2)
    net = Net(C).to(dev, memory_format=torch.channels_last)
    ema = Net(C).to(dev, memory_format=torch.channels_last)
    ck, begin = a.out / 'state.pt', 0
    if a.start and not ck.exists():
        carry_over(net, a.start, classes, dev, gd)
    ema.load_state_dict(net.state_dict())
    ema.eval()
    opt = torch.optim.AdamW([{'params': [p for p in net.parameters() if p.ndim >= 2], 'weight_decay': .05},
                             {'params': [p for p in net.parameters() if p.ndim < 2], 'weight_decay': 0.}], lr=a.lr, betas=(.9, .98), fused=dev == 'cuda')
    if ck.exists():
        z = torch.load(ck, map_location=dev, weights_only=True)
        net.load_state_dict(z['net'])
        ema.load_state_dict(z['ema'])
        opt.load_state_dict(z['opt'])
        begin = z['step']
        g.manual_seed(1000 + begin)
        gd.manual_seed(2000 + begin)
        log('continues from step', begin)

    def save(step):
        torch.save({'net': net.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(), 'step': step, 'classes': classes}, a.out / 'new.pt')
        (a.out / 'new.pt').replace(ck)

    assert a.begin in (-1, begin), f'the saved state is at step {begin}, not {a.begin}'
    end = min(a.stop or a.steps, a.steps)
    line = queue.Queue(12)
    threading.Thread(target=batches, args=(line, begin, end, a.steps, a.parts, a.batch // a.parts, a.drop_share, scripts, sources, g), daemon=True).start()
    alike = scripts.alike.to(dev)
    B, smooth = a.batch // a.parts, .1
    weight = [WEIGHT[n] / sum(WEIGHT[m] for m in names) for n in names]
    sum_, t1 = [0., 0., 0], time.time()
    net.train()
    for step in range(begin, end):
        f = step / a.steps
        lr = a.lr * (min(1, f / a.warm) * .5 * (1 + math.cos(math.pi * max(0, f - a.warm) / (1 - a.warm))) + .005)
        for q in opt.param_groups:
            q['lr'] = lr
        for _ in range(a.parts):
            q = line.get()
            if isinstance(q, Exception):
                raise q
            x, cls, r, could, teaches = q
            x = x.to(dev, non_blocking=True).float().sub_(128).div_(127).to(memory_format=torch.channels_last)
            cls, r, could, teaches = cls.to(dev), r.to(dev), could.to(dev), teaches.to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
                v, u = net(x)
            v, u = v.float(), u.float()
            full, less = u[:B], u[B:]
            which = whole = 0.
            for k, (at, w) in enumerate(zip(scripts.at, weight)):
                c = cls[:, k]
                i = torch.nonzero(c >= 0)[:, 0]
                if not len(i):
                    continue
                c, t = c[i], teaches[i, k]
                lo = F.linear(v[i], net.cls.weight[at[0]:at[1]], net.cls.bias[at[0]:at[1]])
                which = which + w * F.cross_entropy(lo, c - at[0], label_smoothing=smooth)
                with torch.no_grad():                                        # one of the six characters the network finds most similar
                    h = lo.scatter(1, alike[c] - at[0], -1e4).topk(6, 1)[1].gather(1, torch.randint(6, (len(i), 1), device=dev, generator=gd))[:, 0] + at[0]
                good = (F.softplus(-net.fits(full[i], c)) * t).sum() / t.sum().clamp_min(1)
                j = torch.nonzero((cls[r, k] >= 0) & could)[:, 0]
                whole = whole + w * (good + .5 * F.softplus(net.fits(full[i], h)).mean() + F.softplus(net.fits(less[j], cls[r[j], k])).sum() / max(1, len(j)))
            ((which + whole) / a.parts).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            d = min(.9995, (step + 1) / (step + 20))
            pairs = [(e, n) for e, n in zip(ema.state_dict().values(), net.state_dict().values()) if e.is_floating_point()]
            torch._foreach_lerp_([e for e, _ in pairs], [n for _, n in pairs], 1 - d)
        if step % 50 == 0:
            sum_ = [sum_[0] + which.item(), sum_[1] + whole.item(), sum_[2] + 1]
        if step % 500 == 499:
            log(f'step {step + 1}/{a.steps}  which {sum_[0] / sum_[2]:.3f}  whole {sum_[1] / sum_[2]:.3f}  {500 * a.batch / (time.time() - t1):.0f} drawings/s  {(time.time() - t0) / 60:.1f} min')
            sum_, t1 = [0., 0., 0], time.time()
        if step % 5000 == 4999 or step == end - 1:
            save(step + 1)
            last = step == end - 1
            for s in sources + tests if last or step % 10000 == 9999 else []:
                for name, f_, c_, h_, t_ in zip(s.names, s.files, s.cls, s.teaches, s.dev):
                    for k, script in enumerate(names):
                        q = t_[h_[t_, k]]                                # only drawings in the form of the script
                        if len(q) > 50:
                            for turn in (False, True):
                                log('   ', script, name, 'with half of the strokes reversed' if turn else '', check(ema, f_, c_[:, k], q, scripts, scripts.at[k], dev, 20000 if last else 6000, turn))
            t1 = time.time()
    log(f'done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
