"""Teaches the small kana network from the large one and writes it into kana.py. One command; an interrupted run goes on where it stopped.

    python train.py --data ../training/data --teacher ../training/runs/all/state.pt --out runs

--data     font-kana.npz, kana.npz, pen10/11/12.npz, tablet.npz, ja.json and, for measuring, omniglot-kana.npz (steps 1-4 of ../training)
--teacher  the state of the large network (step 5 of ../training)
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / 'training')]
import kana  # noqa: E402
from drawings import BASE, INDEX, LARGE, MARK, MOST, NAMES, SAME, Drawings, pieces, picture, vary  # noqa: E402,F401
from pack import pack  # noqa: E402

ANSWERS = len(NAMES)
SOURCES = 'pen10', 'pen11', 'pen12', 'tablet'                            # handwriting with pen strokes
ON = torch.ones(1, kana.PIECES, dtype=torch.bool)


# --- the network ------------------------------------------------------------------------------------------------------
class Net(nn.Module):
    """The network of kana.py with batch norms."""

    def __init__(self):
        super().__init__()
        planes, side, self.layers, norm = 3, kana.SIDE, nn.ModuleList(), nn.BatchNorm2d
        for k, (many, width, stride) in enumerate(kana.LAYERS):
            conv = lambda i, o, w, s=1, g=1: nn.Conv2d(i, o, w, s, w // 2, groups=g, bias=False)
            self.layers.append(nn.Sequential(conv(planes, planes, width, stride, planes), conv(planes, many, 1), norm(many)) if k else nn.Sequential(conv(3, many, width, stride), norm(many)))
            planes, side = many, -(-side // stride)
        self.whole = nn.Sequential(nn.Conv2d(planes, planes, side, groups=planes, bias=False), norm(planes))
        self.out = nn.Linear(planes, len(kana.BASE) + 3)

    def forward(self, x):
        for f in self.layers:
            y = f(x)
            x = F.relu(x + y if x.shape == y.shape else y)
        y = self.out(F.dropout(F.relu(self.whole(x)).flatten(1), .1, self.training))
        return y[:, BASE] + y[:, len(kana.BASE) + MARK]


class Rounded(nn.Module):
    """The same network with whole-number weights: batch norms are multiplied in, every layer has its own step."""

    def __init__(self, net):
        super().__init__()
        rows = []

        def fold(weight, norm):
            size = norm.weight / (norm.running_var + norm.eps).sqrt()
            rows.extend([weight * size.view(-1, 1, 1, 1), norm.bias - norm.running_mean * size])

        fold(net.layers[0][0].weight, net.layers[0][1])
        for windows, mixture, norm in net.layers[1:]:                    # every window of the same size, its mixture takes the rest
            size = windows.weight.square().mean((1, 2, 3)).sqrt() + 1e-6
            rows.append(windows.weight / size.view(-1, 1, 1, 1))
            fold(mixture.weight * size.view(1, -1, 1, 1), norm)
        fold(net.whole[0].weight, net.whole[1])
        rows += [net.out.weight, net.out.bias]
        self.rows = nn.ParameterList([nn.Parameter(r.detach().clone()) for r in rows])
        self.steps = nn.ParameterList([nn.Parameter((r.detach().abs().mean() / 4).log()) for r in rows])

    def numbers(self):
        scaled = [r / s.exp() for r, s in zip(self.rows, self.steps)]
        return [x + (x.round() - x).detach() for x in scaled]            # rounding lets the gradient through

    def bits(self):
        """About what pack.py needs."""
        total = 0.
        for q in self.numbers():
            m = q.abs().mean() + 1e-4
            total = total + q.numel() * ((1 + m) * torch.log2(1 + m) - m * torch.log2(m) + m / (1 + m))
        return total

    def forward(self, x):
        rows = iter([q * s.exp() for q, s in zip(self.numbers(), self.steps)])
        for k, (many, width, stride) in enumerate(kana.LAYERS):
            if k:
                w = next(rows)
                y = F.conv2d(F.conv2d(x, w, None, stride, width // 2, groups=len(w)), next(rows), next(rows))
            else:
                y = F.conv2d(x, next(rows), next(rows), stride, width // 2)
            x = F.relu(x + y if x.shape == y.shape else y)
        w = next(rows)
        x = F.relu(F.conv2d(x, w, next(rows), groups=len(w))).flatten(1)
        y = F.linear(F.dropout(x, .05, self.training), next(rows), next(rows))
        return y[:, BASE] + y[:, len(kana.BASE) + MARK]


# --- the teacher ------------------------------------------------------------------------------------------------------
class Teacher:
    """The large network, asked only about kana."""

    def __init__(self, state):
        import model
        z = torch.load(state, map_location='cpu', weights_only=True, mmap=True)
        self.paint, self.net = model._paint, model.Net(len(z['classes']))
        self.net.load_state_dict(z['ema'])
        self.net.eval()
        own = [k for k, name in enumerate(z['classes']) if name.startswith('ja:')]
        char = [LARGE.get(z['classes'][k][3:], z['classes'][k][3:]) for k in own]
        self.net.cls.weight.data, self.net.cls.bias.data = self.net.cls.weight.data[own], self.net.cls.bias.data[own]
        self.kana = torch.tensor([k for k, c in enumerate(char) if c in INDEX])
        self.answer = torch.tensor([INDEX[c] for c in char if c in INDEX])

    @torch.no_grad()
    def ask(self, p, new, on):
        """-> probabilities of the answers, and how much of the whole Japanese answer is kana"""
        n, count = len(p), on.sum(1).numpy()
        out, no = np.empty((n, 3, 64, 64), np.float32), np.zeros(n, bool)
        self.paint(((p[on] + .5) * 255).numpy(), new[on].numpy(), np.r_[0, np.cumsum(count)][:-1], count, np.zeros(n, np.float32), no, False, np.zeros(n, np.int64), out, ~no)
        net = self.net
        q = net.cls(net.vec(net.s4(net.s3(net.s2(net.stem(torch.from_numpy(out))))))).softmax(1)[:, self.kana]
        q = torch.zeros(n, ANSWERS).index_add_(1, self.answer, q)
        return q / q.sum(1, True).clamp_min(1e-9), q.sum(1)


# --- drawings ---------------------------------------------------------------------------------------------------------
def printed(data):
    """12 handwriting fonts, KanjiVG, and handwriting where a kana looks like a Chinese character; every drawing once."""
    fonts, d = [Drawings(data / f'{name}-kana.npz'.replace('all-', '')) for name in ('font', 'all')]
    kind = torch.cat([torch.zeros(len(fonts), dtype=torch.long), d.writer.long()])
    d = fonts + d
    seen, keep = set(), []
    for i in range(len(d)):
        key = d.xy[i].numpy().tobytes() + d.new[i].numpy().tobytes() + bytes([int(d.char[i]) & 255])
        if d.char[i] >= 0 and key not in seen:
            seen.add(key)
            keep.append(i)
    d = d.take(torch.tensor(keep))
    d.writer = kind[keep]                                                # 0 printed, 1 written
    return d


def even(d, shares, enough):
    """Chances that give every answer the same weight (half for the voiced ones) and every kind its share of it."""
    count = torch.stack([torch.bincount(d.char[d.writer == k], minlength=ANSWERS).float() for k in range(len(shares))])
    share = torch.tensor(shares)[:, None] * (count / torch.tensor(enough)[:, None]).clamp_max(1)
    share = share / share.sum(0)
    return share[d.writer, d.char] / count[d.writer, d.char] * torch.where(d.char < len(kana.BASE), 1., .5)


def look(net, d, i):
    return net(picture(*d.points(i))).softmax(1)


@torch.no_grad()
def found(net, teacher, path, count, r):
    """Up to four strokes in a row from Chinese handwriting that both networks read as a kana."""
    d = Drawings(path, most=100000)
    none = torch.zeros(0, dtype=torch.long)
    out = Drawings(**{k: v for k, v in d.take(none).dict().items() if k in ('xy', 'new', 'n', 'char')})
    for _ in range(0, count, 1024):
        xy, new, n = np.zeros((1024, MOST, 2), np.uint8), np.zeros((1024, MOST), bool), np.zeros(1024, int)
        k = 0
        while k < 1024:
            i, many = r.randint(len(d)), r.choice([1, 2, 3, 4], p=[.15, .35, .3, .2])
            at = np.r_[np.nonzero(d.new[i, :d.n[i]].numpy())[0], int(d.n[i])]
            if len(at) <= many:
                continue
            j = r.randint(len(at) - many)
            q = d.xy[i, at[j]:at[j + many]].numpy().astype(float)
            size = np.ptp(q, axis=0).max()
            if size >= 45:
                xy[k, :len(q)], new[k, :len(q)], n[k] = ((q - q.min(0)) * 255 / size).round(), d.new[i, at[j]:at[j + many]].numpy(), len(q)
                k += 1
        own = Drawings(xy=xy, new=new, n=n)
        i = torch.nonzero(torch.zeros(1024, ANSWERS).index_add_(1, SAME, look(net, own, torch.arange(1024))).amax(1) > .5)[:, 0]
        if len(i):
            q, much = teacher.ask(*own.points(i))
            top, char = torch.zeros(len(i), ANSWERS).index_add_(1, SAME, q).max(1)
            sure = (top > .7) & (much > .15)
            own = own.take(i[sure])
            out += Drawings(xy=own.xy, new=own.new, n=own.n, char=char[sure])
    return out


def lessons(d, chances, teacher, count, strength=2.):
    """Varied drawings with the teacher's answers."""
    out, kept = [], 0
    while kept < count:
        q, new = vary(*d.points(torch.multinomial(chances, 128, True)), strength * torch.rand(128))
        answer, much = teacher.ask(q, new, ON.expand(128, -1))
        ok = much > .1
        out.append((q[ok].half(), new[ok], answer[ok].half()))
        kept += int(ok.sum())
    return [torch.cat(v) for v in zip(*out)]


# --- teaching ---------------------------------------------------------------------------------------------------------
@torch.no_grad()
def right(net, d, strength=0., times=1):
    """Share of right first answers in hiragana and in katakana; ヘ and へ, リ and り count as one."""
    net.eval()
    ok = []
    for i in torch.arange(len(d)).repeat(times).split(256):
        x = picture(*vary(*d.points(i), torch.full((len(i),), strength)), ON.expand(len(i), -1)) if strength else picture(*d.points(i))
        ok.append(SAME[net(x).argmax(1)] == SAME[d.char[i]])
    ok, hiragana = torch.cat(ok).float(), torch.tensor([NAMES[c] in kana.HIRAGANA for c in d.char]).repeat(times)
    return ' '.join(f'{ok[m].mean() * 100:.2f}' for m in (hiragana, ~hiragana))


def teach(net, loss, steps, rate, tuning, path, name):
    """-> running mean of the weights; the state is kept every 1,000 steps"""
    import copy
    mean = copy.deepcopy(net)
    slow = [p for k, p in net.named_parameters() if 'steps' in k]
    opt = torch.optim.AdamW([dict(params=[p for k, p in net.named_parameters() if 'steps' not in k], top=rate), dict(params=slow, top=2e-3)], lr=rate, weight_decay=0 if slow else 1e-4)
    begin, state, t = 0, path.with_suffix('.state'), time.time()
    if state.exists():
        z = torch.load(state, weights_only=True)
        net.load_state_dict(z['net']), mean.load_state_dict(z['mean']), opt.load_state_dict(z['opt'])
        begin = z['step']
    for step in range(begin + 1, steps + 1):
        net.train()
        for group in opt.param_groups:
            group['lr'] = group['top'] * min(1, step / 200) * (.5 + .5 * math.cos(math.pi * step / steps)) + 1e-6
        opt.zero_grad()
        value = loss(net, step / steps)
        value.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.)
        opt.step()
        with torch.no_grad():
            for a, b in zip(mean.state_dict().values(), net.state_dict().values()):
                a.lerp_(b, 1 - min(.998, step / (step + 20))) if a.is_floating_point() else a.copy_(b)
        if step % 1000 == 0 or step == steps:
            torch.save(dict(net=net.state_dict(), mean=mean.state_dict(), opt=opt.state_dict(), step=step), state)
            print(f'{name} {step}/{steps}  loss {float(value.detach()):.3f}  tuning writers {right(mean, tuning)}  varied {right(mean, tuning, .7, 4)}  {time.time() - t:.0f} s', flush=True)
    torch.save(mean.state_dict(), path)
    return mean


def write(net, path):
    """Whole numbers -> kana.py"""
    text = pack([[int(v) for v in q.detach().round().flatten()] for q in net.numbers()])
    source = path.read_text(encoding='utf-8')
    source = re.sub(r'(?m)^STEPS = .*$', lambda m: 'STEPS = ' + ' '.join(f'{float(s.exp()):.4g},'.replace('0.', '.') for s in net.steps)[:-1], source)
    source = re.sub(r'(?s)WEIGHTS = r""".*?"""', lambda m: 'WEIGHTS = r"""\n' + '\n'.join(text[i:i + 120] for i in range(0, len(text), 120)) + '\n"""', source)
    path.write_text(source, encoding='utf-8')
    print(path, len(source.encode()), 'bytes, the weights', len(text))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--data', type=Path, required=True)
    a.add_argument('--teacher', type=Path, required=True)
    a.add_argument('--out', type=Path, default=Path('runs'))
    a.add_argument('--bits', type=float, default=110000, help='what the weights may take')
    a.add_argument('--steps', type=int, default=30000)
    a.add_argument('--threads', type=int, default=8)
    a.add_argument('--quick', action='store_true', help='a few steps of everything, only to see that it runs')
    a = a.parse_args()
    few = 1000 if a.quick else 1
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    torch.manual_seed(1)
    tuning, teacher = Drawings(a.data / 'omniglot-kana.npz'), None
    tuning = tuning.take(tuning.part == 1)
    known = printed(a.data)

    def need(path, make):
        if not path.exists():
            nonlocal teacher
            teacher = teacher or Teacher(a.teacher)
            torch.save(make(), path.with_suffix('.new'))
            path.with_suffix('.new').rename(path)
        return torch.load(path, weights_only=True, mmap=True)

    # 1. a first network from the fonts, which looks for kana in Chinese handwriting; the teacher confirms them
    net, chances = Net(), even(known, (.6, .4), (1., 1.))
    if not (a.out / 'first.pt').exists():
        def loss(net, _):
            i = torch.multinomial(chances, 384, True)
            q, new = vary(*known.points(i), 1.5 * torch.rand(384))
            return F.cross_entropy(net(picture(q, new, ON.expand(384, -1), True)), known.char[i], label_smoothing=.05)
        teach(net, loss, 3000 // few, 4e-3, tuning, a.out / 'first.pt', 'first')
    net.load_state_dict(torch.load(a.out / 'first.pt', weights_only=True))
    net.eval()
    for k, name in enumerate(SOURCES):
        z = need(a.out / f'found-{name}.pt', lambda: found(net, teacher, a.data / f'{name}.npz', 200 * 1024 // few, np.random.RandomState(k)).dict())
        i = torch.cat([torch.nonzero(z['char'] == c)[:1200, 0] for c in range(ANSWERS)])
        known += Drawings(**{f: v[i] for f, v in z.items()}, writer=torch.full((len(i),), 2))
    print(len(known), 'drawings; printed, written, found:', torch.bincount(known.writer).tolist(), flush=True)
    # 2. varied drawings with the teacher's answers
    chances = even(known, (.45, .2, .35), (12., 30., 60.))
    parts = [need(a.out / f'lessons-{k}.pt', lambda: lessons(known, chances, teacher, 40000 // few)) for k in range(12)]

    def lesson(net):
        q, new, answer = parts[int(torch.randint(len(parts), ()))]
        i = torch.randint(len(q), (384,))
        soft = answer[i].float() ** (1 / 1.5)
        return F.cross_entropy(net(picture(q[i].float(), new[i], ON.expand(384, -1), True)), soft / soft.sum(1, True))

    # 3. the network, 4. the same with whole numbers that fit into the file
    net = Net()
    if (a.out / 'net.pt').exists():
        net.load_state_dict(torch.load(a.out / 'net.pt', weights_only=True))
    else:
        net = teach(net, lambda net, _: lesson(net), a.steps // few, 4e-3, tuning, a.out / 'net.pt', 'net')
    net.eval()
    whole = Rounded(net)
    if (a.out / 'rounded.pt').exists():
        whole.load_state_dict(torch.load(a.out / 'rounded.pt', weights_only=True))
    else:
        squeeze = lambda net, done: lesson(net) + 5 * F.relu(net.bits() / (a.bits * (1 + max(0., 1 - 2 * done))) - 1)
        whole = teach(whole, squeeze, a.steps * 2 // 3 // few, 1e-3, tuning, a.out / 'rounded.pt', 'rounded')
    path = Path(kana.__file__)
    if a.quick:
        (a.out / 'kana.py').write_text(path.read_text(encoding='utf-8'), encoding='utf-8')
        path = a.out / 'kana.py'
    write(whole, path)


if __name__ == '__main__':
    main()
