"""python test.py: the file keeps its promises. Needs nothing but Python 3.9 or newer."""
import ast
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import kana
from pack import pack

FILE = Path(__file__).with_name('kana.py')
SAMPLES = json.loads(FILE.with_name('samples.json').read_text(encoding='utf-8'))      # [kana, strokes], our own drawings


def test_file():
    text = FILE.read_bytes()
    assert len(text) < 27000, len(text)
    names = {n.id for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Name)}
    assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(ast.parse(text)))
    assert not names & {'__import__', '__builtins__', 'eval', 'exec', 'compile'}


def test_weights():
    r = random.Random(4)
    rows = [[round(r.gauss(0, s)) for _ in range(n)] for s, n in ((3, 999), (400, 7), (0, 5), (1, 0), (.6, 2000))]
    assert kana.unpack(pack(rows), [len(q) for q in rows]) == rows


def test_reading():
    for char, strokes in SAMPLES:
        best = kana.read(strokes)
        assert best[0][0] == char, (char, best)
        whole = kana.read(strokes, count=999)
        assert abs(sum(p for _, p in whole) - 1) < 1e-9 and len(whole) == len(kana.CHARS)


def test_same_drawing():
    """Another place, size, order and direction of the strokes, and points of any type: the same answer."""
    for char, strokes in SAMPLES:
        other = [[(7 * x - 900, 7 * y + 40, 'more') for x, y, *_ in reversed(s)] for s in reversed(strokes)]
        for (a, p), (b, q) in zip(kana.read(strokes), kana.read(other)):
            assert a == b and abs(p - q) < 1e-3, (char, a, b, p, q)


def test_choice():
    line = [[(0, 50), (40, 10), (100, 70)]]
    assert kana.read(line, only=kana.HIRAGANA)[0][0] == 'へ' and kana.read(line, only=kana.KATAKANA)[0][0] == 'ヘ'
    assert all(c in kana.HIRAGANA for c, _ in kana.read(line, only=kana.HIRAGANA, count=999))


def test_bad_input():
    for bad in ([], [[]], [[(float('nan'), 0), (1, 1)]], [[(float('inf'), 0), (1, 1)]]):
        try:
            kana.read(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert kana.read([[(5, 5)]])                                                  # a dot is a drawing


def test_command_line():
    run = lambda text: subprocess.run([sys.executable, '-I', '-X', 'utf8', str(FILE)], input=text, capture_output=True, text=True, encoding='utf-8')
    char, strokes = SAMPLES[0]
    q = run(json.dumps(strokes) * 2 + '\n' + json.dumps(strokes))
    assert q.returncode == 0 and [s.split()[0] for s in q.stdout.splitlines()] == [char] * 3, q
    for bad in ('[[[1,2]', 'print(1)', '[[1,2],[3,4]]', '[[["a"]]]', '{}'):
        q = run(bad)
        assert q.returncode and 'expected' in q.stderr and 'Traceback' not in q.stderr, (bad, q)


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            t = time.time()
            test()
            print(name, f'{time.time() - t:.2f} s')
