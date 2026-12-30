"""The trained network -> one page.

    python pack.py mini-zh [hanjink-mini.html]

mini-zh.json and mini-zh.bin are what small_net.py writes: the list of layers, and their weights as whole numbers.
"""
import json
import sys
from pathlib import Path

import numba
import numpy as np

HERE = Path(__file__).resolve().parent
ROOM = 9 * 40                               # chances kept for one tensor


@numba.njit
def _bit(state, digits, p, i, one):
    """state: low, range, how many digits. The range never has more than seven digits, so floats hold everything exactly."""
    split = np.floor(state[1] / 65536) * ((p[i] + p[i + 1]) >> 1)
    if one:
        state[1] = split
        p[i] += (65536 - p[i]) >> 4
        p[i + 1] += (65536 - p[i + 1]) >> 7
    else:
        state[0] += split
        state[1] -= split
        p[i] -= p[i] >> 4
        p[i + 1] -= p[i + 1] >> 7
    top = 94. ** 6
    if state[0] >= top * 94:                # carry into the digits already written
        state[0] -= top * 94
        j = int(state[2]) - 1
        while digits[j] == 93:
            digits[j] = 0
            j -= 1
        digits[j] += 1
    while state[1] < top:
        q = np.floor(state[0] / top)
        digits[int(state[2])] = int(q)
        state[2] += 1
        state[0] = (state[0] - q * top) * 94
        state[1] *= 94


@numba.njit
def _numbers(state, digits, v, row, fine):
    p, half = np.full(ROOM, 32768, np.int64), np.zeros(2, np.int64)
    for j in range(3, -1, -1):
        half[:] = 32768
        _bit(state, digits, half, 0, fine >> j & 1 == 1)
    u = v >> fine
    for i in range(len(v)):
        near = (abs(u[i - 1]) if i % row else 0) + (abs(u[i - 2]) if i % row > 1 else 0) + (abs(u[i - row]) if i >= row else 0)
        c, m = 40 * min(8, near), abs(u[i])
        _bit(state, digits, p, c, m == 0)
        if m:
            _bit(state, digits, p, c + 2, u[i] < 0)
            for j in range(1, m + 1):
                _bit(state, digits, p, c + 2 + 2 * j, m > j)
        for j in range(fine - 1, -1, -1):
            half[:] = 32768
            _bit(state, digits, half, 0, v[i] >> j & 1 == 1)


def encode(tensors):
    """[whole numbers in the shape (rows, row)] -> text of printable ASCII, 120 to a line; the size of every tensor"""
    new = lambda n: (np.array([0., 94. ** 7, 0.]), np.zeros(n, np.int64))
    state, digits = new(sum(5 * t.size + 100 for t in tensors))
    sizes = []
    for t in tensors:
        t = np.asarray(t, np.int64)
        row = t[0].size if t.ndim > 1 else len(t)
        t = t.reshape(-1)
        least = next(f for f in range(16) if np.abs(t >> f).max() <= 18)
        tried = {}
        for fine in range(least, min(least + 4, 16)):      # how many binary digits are not worth guessing: the shortest wins
            a = new(5 * t.size + 100)
            _numbers(*a, t, row, fine)
            tried[fine] = a[0][2]
            if t.size > 100000:                              # large tables hold small numbers
                break
        before = state[2]
        _numbers(state, digits, t, row, min(tried, key=tried.get))
        sizes.append(int(state[2] - before))
    low, top = state[0], 94. ** 6
    n = int(state[2])
    for _ in range(7):
        q = low // top
        digits[n] = int(q)
        low = (low - q * top) * 94
        n += 1
    while digits[n - 1] == 0:               # the reader takes missing digits for zeros
        n -= 1
    text = ''.join(chr(33 + d) for d in digits[:n])
    return '\n'.join(text[i:i + 120] for i in range(0, len(text), 120)), sizes


def load(path):
    """-> steps for net.js, [scales, biases, weights] of every layer in turn, characters beyond GB 2312, how far rare ones are held back"""
    h, raw = json.loads(Path(f'{path}.json').read_text(encoding='utf-8')), Path(f'{path}.bin').read_bytes()
    drawn = {k: h[k] for k in ('size', 'margin', 'width', 'reach', 'press', 'lean', 'same', 'closed', 'scale_step', 'bias')}
    assert drawn == dict(size=64, margin=3, width=2.4, reach=2, press=3.5, lean=.8, same=1e-3, closed=.01, scale_step=16, bias=512), 'net.js draws and scales with other constants'
    steps, numbers = [], []
    take = lambda at, n, kind: np.frombuffer(raw, kind, n, at).astype(np.int64)
    for l in h['layers']:
        own = l['kind'] == 'depthwise'
        n = l['out'] * (1 if own else l['in']) * l['k'] ** 2
        numbers += [-take(l['at'] + n, l['out'], np.uint8), take(l['at'] + n + l['out'], l['out'], '<i2'), take(l['at'], n, np.int8).reshape(l['out'], -1)]
        steps += [['keep']] * l['keep'] + [['conv', l['out'], l['k'], l['stride'], l['in'] if own else 1, l['pad']]] + [['relu']] * l['relu'] + [['add']] * l['add']
    chars, t = list(h['chars']), h['table']
    standard = [bytes((r, c)).decode('gb2312') for r in range(0xb0, 0xf8) for c in range(0xa1, 0xff) if r != 0xd7 or c < 0xfa]
    rest = [c for c in chars if c not in set(standard)]
    order = [chars.index(c) for c in standard + rest]          # the browser knows the standard, so only the rest is written out
    signs = np.unpackbits(np.frombuffer(raw, np.uint8, len(chars) * t['d'] // 8, t['at'])).reshape(len(chars), -1).astype(np.int64) * 2 - 1
    numbers += [-take(t['at'] + signs.size // 8, len(chars), np.uint8)[order], np.zeros(len(chars), np.int64), signs[order]]
    steps.append(['conv', len(chars)])
    assert not h['rare_penalty'] or set(h['rare']) == set(standard[3755:] + rest)
    return steps, numbers, ''.join(rest), h['rare_penalty']


def page(steps, numbers, rest, rare):
    flat = []
    for s, b, w in zip(*[iter(numbers)] * 3):                  # of the scales only the distance from the middle one
        middle = np.int64(np.median(s))
        flat += [np.array([middle]), s - middle, b, w]
    text, sizes = encode(flat)
    assert not any(x in text.lower() for x in ('</script', '<script')), 'the weights happen to spell a tag: another length of line in encode() helps'
    html = (HERE / 'page.html').read_text(encoding='utf-8')
    fill = {'net.js': (HERE / 'net.js').read_text(encoding='utf-8').strip(), 'about': json.dumps({'steps': steps, 'rest': rest, 'rare': rare}, ensure_ascii=False, separators=(',', ':')), 'weights': text}
    for name, value in fill.items():
        assert html.count(f'/*{name}*/') == 1, name
        html = html.replace(f'/*{name}*/', value)
    return html, sizes


def main():
    steps, numbers, rest, rare = load(sys.argv[1])
    html, sizes = page(steps, numbers, rest, rare)
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'hanjink-mini.html'
    out.write_text(html, encoding='utf-8')
    print(f'{"weights":>16} {"how many":>10} {"bits each":>10} {"characters":>11}')
    for w, (_, scales, biases, size) in zip(numbers[2::3], zip(*[iter(sizes)] * 4)):
        print(f'{"x".join(map(str, w.shape)):>16} {w.size:>10,} {size * np.log2(94) / w.size:>10.2f} {size:>11,}   and for scales and biases {scales + biases:,}')
    print(f'{out}: {out.stat().st_size:,} bytes, of them {out.stat().st_size - sum(sizes) - sum(sizes) // 120:,} for everything but the weights')


if __name__ == '__main__':
    main()
