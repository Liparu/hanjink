"""state.pt -> one ONNX file for one script, which takes pen points and draws them itself.

    python export.py runs/all/state.pt zh --data data --out models

Inputs   points   float32 (n, s, 2)  x to the right, y down, any unit and place
         stroke   int64   (n, s)     number of the stroke a point belongs to; -1 fills up shorter drawings at the end
         expected int64   (n)        index of the expected character; any valid index if only `scores` is wanted
Outputs  scores   float32 (n, chars) log-probability of every character of the script, `rare` ones held back by `rare_penalty`
         other    int64   (n)        the most probable character that is not drawn like the expected one
         margin   float32 (n)        log-odds of the expected character against `other`, without the preference for common characters
         complete float32 (n)        how surely this is the whole, correct expected character
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

from model import CLOSED, LEAN, MARGIN, PER_CLASS, PRESS, REACH, SAME, SIZE, WIDTH, Net, Samples
from train import SOURCES


def origin(folder, script, spec):
    """What every character was taught from, the best source it has: pen (handwritten strokes), image (handwriting traced from
    pictures), composed (put together from parts of handwriting), font (handwriting fonts), model (printed stroke models only),
    foreign (only drawings in another national form: they taught the menu, not the judge)."""
    kind = {'pen': 'pen', 'tablet': 'pen', 'image': 'image', 'font': 'font', 'kana': 'font', 'template': 'model', 'kanjivg': 'model'}
    out = {}
    for name, (files, _, _, taught) in SOURCES.items():
        if script not in taught:
            continue
        other_form = set(spec.get('foreign', {}).get(name, ''))
        for f in files:
            z = np.load(folder / f'{f}.npz')
            for c in {chr(c) for c in np.unique(z['char'][z['part'] == 0])}:
                out.setdefault(c, set()).add('foreign' if c in other_form else kind.get(name, 'composed'))
    for g in spec.get('alike', []):
        both = set().union(*[out.get(c, set()) for c in g])
        for c in g:
            out[c] = both
    order = ['pen', 'image', 'composed', 'font', 'model', 'foreign']
    return [next((k for k in order if k in out.get(c, ())), 'none') for c in spec['chars']]


class Reader(nn.Module):
    def __init__(self, net, alike, prior, order=()):
        """order: groups of characters drawn the same way, as numbers, the more common one first"""
        super().__init__()
        self.net = net
        self.sizes, place = sorted({len(g) for g in order}), torch.arange(len(alike))
        at = len(alike)
        for k in self.sizes:
            g = torch.tensor([g for g in order if len(g) == k])
            self.register_buffer(f'order{k}', g)
            place[g.flatten()] = at + torch.arange(g.numel())
            at += g.numel()
        self.register_buffer('place', place)
        self.register_buffer('prior', prior)
        self.register_buffer('alike', alike)
        self.register_buffer('grid', torch.arange(SIZE, dtype=torch.float32))

    def picture(self, p, stroke):
        on = (stroke >= 0)[..., None]
        big = 1e9
        lo = torch.where(on, p, torch.full_like(p, big)).amin(1, True)
        hi = torch.where(on, p, torch.full_like(p, -big)).amax(1, True)
        unit = 255 / (hi - lo).amax(-1, True).clamp_min(1e-6)
        p = torch.where(on, (p - lo) * unit, torch.zeros_like(p))
        hi = (hi - lo) * unit
        lo = torch.zeros_like(hi)
        same = (torch.cat([stroke[:, 1:] == stroke[:, :-1], torch.zeros_like(stroke[:, :1], dtype=torch.bool)], 1) & (stroke >= 0))[..., None]
        steps = lambda z: torch.where(same, torch.cat([z[:, 1:], z[:, -1:]], 1) - z, torch.zeros_like(z))
        step = steps(p)
        mid = p + step / 2
        end = ~same & torch.cat([torch.zeros_like(same[:, :1]), same[:, :-1]], 1)   # the end of a stroke is no line; a lone dot counts a little
        ink = ((step * step).sum(-1, True).sqrt() + .255) * (on & ~end)     # the frame of model._frame
        tiny = .255
        ink = ink.expand(-1, -1, 2)
        for _ in range(2):
            all_ = ink.sum(1, True).clamp_min(1e-9)
            c = (ink * mid).sum(1, True) / all_
            far = REACH * ((ink * ((mid - c) ** 2 + step * step / 12)).sum(1, True) / all_).sqrt() + tiny
            a, b = torch.maximum(lo, c - far), torch.minimum(hi, c + far)
            ink = ink * ((mid >= a - tiny) & (mid <= b + tiny))
        side = (b - a).amax(-1, True)
        back = (torch.minimum(side, hi - lo) - (b - a)) / ((a - lo) + (hi - b)).clamp_min(1e-9)
        a, b = a - (a - lo) * back, b + (hi - b) * back
        s = (SIZE - 1 - 2 * MARGIN) / side.clamp_min(1e-3)
        half = (b - a) / 2 * s
        q = (p - (a + b) / 2) * s
        over = (q.abs() - half).clamp_min(0)
        q = torch.sign(q) * (torch.minimum(q.abs(), half) + PRESS * (1 - torch.exp(-over / PRESS))) + (SIZE - 1) / 2
        q = torch.where(on, q, torch.full_like(q, -1e3))
        v = steps(q)
        dx = self.grid[None, None] - q[..., 0:1]                          # (n, s, 64): the distance formula splits into rows and columns
        dy = self.grid[None, None] - q[..., 1:2]
        ll = (v * v).sum(-1, True) + 1e-6
        t = ((dx * (v[..., 0:1] / ll))[:, :, None, :] + (dy * (v[..., 1:2] / ll))[:, :, :, None]).clamp(0, 1)
        ex = dx[:, :, None, :] - t * v[..., 0:1, None]
        ey = dy[:, :, :, None] - t * v[..., 1:2, None]
        d = ex * ex + ey * ey
        near = d.amin(1, True)
        ink = (.5 + WIDTH / 2 - near.sqrt()).clamp(0, 1)
        close = ((d <= near + SAME) & (ll > 2e-6)[..., None]).to(v.dtype).flatten(2)       # (n, s, 4096): the closest lines, their directions are averaged
        whole = (stroke[:, :, None] == stroke[:, None]).to(v.dtype) @ v            # every stroke counts as drawn to the right and down
        whole = whole[..., 1:] + LEAN * whole[..., :1]
        way = v / ll.sqrt() * torch.sign(whole) * (whole.abs() >= CLOSED)
        way = (way.transpose(1, 2) @ close / close.sum(1, True).clamp_min(1)).unflatten(2, (SIZE, SIZE))
        return torch.cat([ink, ink * way], 1)

    def forward(self, points, stroke, expected):
        a, b = self.net(self.picture(points, stroke))
        raw = self.net.cls(a)                                            # the judge compares without the preference for common characters
        scores = F.log_softmax(raw + self.prior, 1)
        if self.sizes:                                                   # the drawing cannot tell which of them is meant: the best score goes to the most common
            best = [scores[:, getattr(self, f'order{k}')].topk(k, 2)[0].flatten(1) for k in self.sizes]
            scores = torch.cat([scores, *best], 1)[:, self.place]
        same = self.alike[expected]
        own = raw.gather(1, same).amax(1)
        best, other = raw.scatter(1, same, -1e9).max(1)
        return scores, other, own - best, self.net.fits(b, same).amax(1)


def small(m, classes):
    """Weights as int8 with one scale per row (per character in the last layer); they are floats again after loading."""
    g = m.graph
    last = {n.input[1] for n in g.node if n.op_type == 'MatMul'}
    nodes = []
    for t in list(g.initializer):
        a = numpy_helper.to_array(t)
        if a.dtype != np.float32 or a.size < 5000 or a.ndim < 2:
            continue
        axis = 0 if t.name in last and a.ndim == 2 and a.shape[1] == classes else tuple(range(1, a.ndim))
        s = np.abs(a).max(axis, keepdims=True) / 127 + 1e-12
        q = np.round(a / s).clip(-127, 127).astype(np.int8)
        g.initializer.remove(t)
        g.initializer.extend([numpy_helper.from_array(q, t.name + '_q'), numpy_helper.from_array(s.astype(np.float32), t.name + '_s')])
        nodes += [helper.make_node('Cast', [t.name + '_q'], [t.name + '_f'], to=TensorProto.FLOAT),
                  helper.make_node('Mul', [t.name + '_f', t.name + '_s'], [t.name])]
    for i, n in enumerate(nodes):
        g.node.insert(i, n)


def clean(m):
    """Short plain names and no trace of the machine it was made on."""
    g = m.graph
    keep = {x.name for x in [*g.input, *g.output]}
    new = {}
    name = lambda x: x if x in keep or not x else new.setdefault(x, f'v{len(new)}')
    for i, n in enumerate(g.node):
        n.name, n.doc_string = f'n{i}', ''
        n.input[:] = [name(x) for x in n.input]
        n.output[:] = [name(x) for x in n.output]
        del n.metadata_props[:]
        if n.op_type in ('If', 'Loop', 'Scan'):
            raise SystemExit('a subgraph would need cleaning too')
    for t in g.initializer:
        t.name, t.doc_string = name(t.name), ''
        del t.metadata_props[:]
    del g.value_info[:], g.metadata_props[:], m.metadata_props[:], m.functions[:]
    for x in [*g.input, *g.output]:
        x.doc_string = ''
        del x.metadata_props[:]
    m.producer_name = m.producer_version = m.doc_string = g.doc_string = m.domain = ''
    g.name = 'handwriting'
    used = {n.domain for n in g.node}
    for o in [o for o in m.opset_import if o.domain not in used and o.domain]:
        m.opset_import.remove(o)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('state')
    a.add_argument('script')
    a.add_argument('--data', type=Path, default=Path('data'))
    a.add_argument('--out', type=Path, default=Path('models'))
    a.add_argument('--rare', type=float, default=0., help='how far the menu holds back the rare characters of data/<script>.json')
    a = a.parse_args()
    z = torch.load(a.state, map_location='cpu', weights_only=True)
    spec = json.loads((a.data / f'{a.script}.json').read_text(encoding='utf-8'))
    chars = list(spec['chars'])
    all_ = {c: i for i, c in enumerate(z['classes'])}
    pick = torch.tensor([all_.get(f'{a.script}:{c}', -1) for c in chars])
    assert (pick >= 0).all(), 'characters missing in the network: ' + ''.join(c for c, i in zip(chars, pick) if i < 0)
    w = {k: (v[pick] if k in PER_CLASS else v) for k, v in z['ema'].items()}
    net = Net(len(chars))
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in w.items()})
    at = {c: i for i, c in enumerate(chars)}
    k = max([len(g) for g in spec.get('alike', [])] + [1])
    alike = torch.arange(len(chars))[:, None].repeat(1, k)
    for g in spec.get('alike', []):
        q = [at[c] for c in g if c in at]
        for i in q:
            alike[i] = torch.tensor(([i] + [j for j in q if j != i] + [i] * k)[:k])
    rare = set(spec.get('rare', '')) if a.rare else set()
    r = Reader(net, alike, torch.tensor([-a.rare if c in rare else 0. for c in chars]),
               [[at[c] for c in g] for g in spec.get('alike', []) if g not in spec.get('told_apart', [])]).eval()
    n, s = torch.export.Dim('n'), torch.export.Dim('s')
    p = torch.rand(2, 40, 2) * 200
    st = torch.arange(40)[None].repeat(2, 1) // 9
    st[1, 30:] = -1
    e = torch.tensor([5, 9])
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / f'{a.script}.onnx'
    torch.onnx.export(r, (p, st, e), str(f), input_names=['points', 'stroke', 'expected'], output_names=['scores', 'other', 'margin', 'complete'],
                      dynamic_shapes={'points': {0: n, 1: s}, 'stroke': {0: n, 1: s}, 'expected': {0: n}}, dynamo=True, external_data=False, optimize=True)
    m = onnx.load(str(f))
    small(m, len(chars))
    clean(m)
    onnx.checker.check_model(m)
    onnx.save(m, str(f))
    raw = f.read_bytes()
    for x in (str(Path.home()), str(Path.cwd()), '.py', 'site-packages'):
        assert x.encode() not in raw, f'a path stayed in the file: {x}'
    import onnxruntime as ort                                            # the same drawings through the file and through the trained network
    q = Samples(a.data / 'template.npz')
    xy, new, mask = q.get(torch.arange(0, len(q.n), max(1, len(q.n) // 48))[:48])
    st = torch.where(mask, new.long().cumsum(1) - 1, -1)
    e = torch.arange(len(xy)) * 7 % len(chars)
    o = ort.InferenceSession(str(f), providers=['CPUExecutionProvider']).run(None, {'points': xy.numpy(), 'stroke': st.numpy(), 'expected': e.numpy()})
    with torch.no_grad():
        t = [v.numpy() for v in r(xy, st, e)]
    print(f, f'{len(raw) / 1e6:.2f} MB, {len(chars)} characters; against the trained network on {len(xy)} drawings: same first {(o[0].argmax(1) == t[0].argmax(1)).mean():.0%},',
          'largest difference of margin and completeness', [round(float(np.abs(o[i] - t[i]).max()), 3) for i in (2, 3)])
    meta = {'format': 1, 'script': a.script, 'chars': chars, 'alike': spec.get('alike', []), 'learned_from': origin(a.data, a.script, spec), 'rare': ''.join(c for c in chars if c in rare),
            'rare_penalty': a.rare, 'thresholds': {}}
    (a.out / f'{a.script}.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
