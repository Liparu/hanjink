"""Reads drawings with the page itself, in real browsers without a network, and says how often it is right, how long it takes and how large it is.

    pip install playwright numpy onnxruntime && playwright install chromium firefox
    python mini/measure.py                              # 3,600 drawings of the benchmark (benchmark/fetch.py brings them)
    python mini/measure.py --set all --jobs 8           # the whole competition set, 224,590 drawings
    python mini/measure.py --drawings mine.jsonl        # your own, one {"char": "千", "strokes": [...]} a line

Beside it stands the full model (models/zh.onnx) on the same drawings. A few drawings are also drawn on the page with the mouse.
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'benchmark'), str(HERE.parent / 'python')]


def drawings(a):
    if a.drawings:
        out = [(d['char'], d['strokes']) for d in map(json.loads, a.drawings.open(encoding='utf-8'))]
    else:
        import ink
        from tasks import table
        wanted = None if a.set == 'all' else {r[0] for r in table('recognize')}
        out = [(i.char, i.strokes) for i in ink.casia2013() if wanted is None or i.id in wanted]
    if a.most and len(out) > a.most:
        out = random.Random(1).sample(out, a.most)
    return out


def browser(name, page_file, part, by_hand):
    """-> what the page found, milliseconds of every reading, milliseconds from opening to the first answer, [drawn by mouse: same first, same ten, how many], messages, version"""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = getattr(p, name).launch()
        page = b.new_context(offline=True, viewport={'width': 1000, 'height': 700}).new_page()
        trouble = []
        page.on('request', lambda r: trouble.append(f'asked for {r.url}') if not r.url.startswith(('file:', 'data:', 'blob:')) else None)
        page.on('pageerror', lambda e: trouble.append(str(e)))
        start = time.time()
        page.goto(Path(page_file).resolve().as_uri())
        page.evaluate('async () => { await reader.read([[[0, 0], [1, 1]]]); }')
        first = (time.time() - start) * 1000
        found, ms = [], []
        for i in range(0, len(part), 100):
            for f, t in page.evaluate('''async all => { const out = []; for (const s of all) { const t = performance.now(), f = await reader.read(s); out.push([f, performance.now() - t]); } return out; }''',
                                      [s for _, s in part[i:i + 100]]):
                found.append(f)
                ms.append(t)
        hand = [0, 0, 0]
        box = page.locator('#pad').bounding_box()
        for _, strokes in part if by_hand else ():
            q = [c for s in strokes for c in s]
            x0, y0 = min(c[0] for c in q), min(c[1] for c in q)
            k = box['width'] * .8 / max(max(c[0] for c in q) - x0, max(c[1] for c in q) - y0, 1e-9)
            strokes = [[(round(box['x'] + box['width'] * .1 + (x - x0) * k), round(box['y'] + box['width'] * .1 + (y - y0) * k)) for x, y, *_ in s] for s in strokes]      # whole pixels, as a mouse has them
            drawn = []
            for s in strokes:                                  # a mouse reports fewer points than a tablet: at least 3 % of the square apart
                some = [s[0]]
                for j, c in enumerate(s):
                    if j == len(s) - 1 or max(abs(c[0] - some[-1][0]), abs(c[1] - some[-1][1])) > .03 * box['width']:
                        some.append(c)
                drawn.append(some)
                for j, c in enumerate(some):
                    page.mouse.move(*c)
                    if not j:
                        page.mouse.down()
                page.mouse.up()
            page.wait_for_function("document.getElementById('found').className === ''")      # the newest drawing has been read
            f = page.evaluate('s => reader.read(s)', drawn)       # the same points without the mouse
            seen = page.locator('#found button').all_inner_texts()
            hand = [hand[0] + (seen[0] == f[0]), hand[1] + (seen == f), hand[2] + 1]
            page.click('#clear')
        version = b.version
        b.close()
    return found, ms, first, hand, trouble, version


def full(part):
    from hanjink import Recognizer
    zh = Recognizer('zh', HERE.parent / 'models')
    return [[c for c, _ in zh.recognize(s, 10)] for _, s in part]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--page', type=Path, default=HERE / 'hanjink-mini.html')
    a.add_argument('--set', choices=['samples', 'all'], default='samples')
    a.add_argument('--drawings', type=Path)
    a.add_argument('--most', type=int, default=0, help='a random choice of so many drawings')
    a.add_argument('--browsers', nargs='+', default=['chromium', 'firefox'])
    a.add_argument('--by-hand', type=int, default=10, help='how many drawings the mouse also draws on the page')
    a.add_argument('--jobs', type=int, default=4)
    a.add_argument('--no-full', action='store_true', help='leave the full model out')
    a.add_argument('--out', type=Path, help='keep every answer, one JSON line a drawing')
    a = a.parse_args()
    try:
        from engines import variants
        same = variants()                                      # traditional forms count as right, as in the benchmark
    except FileNotFoundError:
        same = {}
    every = drawings(a)
    parts = [every[i::a.jobs] for i in range(a.jobs) if every[i::a.jobs]]
    size = a.page.stat().st_size
    print(f'{a.page.name}: {size:,} bytes; {len(every):,} drawings')
    print(f'{"":<28}{"first":>8}{"in 5":>8}{"in 10":>8}{"ms, middle":>12}{"slowest 5 %":>13}{"to first answer":>17}   drawn by mouse')
    answers = {}

    def row(title, found, rest=''):
        back = [None] * len(every)
        for i, f in enumerate(found):
            back[i::a.jobs] = f
        answers[title] = back
        place = [next((k for k, x in enumerate(f) if x == c or x in same.get(c, ())), 99) for f, (c, _) in zip(back, every)]
        print(f'{title:<28}' + ''.join(f'{100 * sum(p < k for p in place) / len(place):>8.1f}' for k in (1, 5, 10)) + rest, flush=True)
    failed = False
    with ProcessPoolExecutor(a.jobs) as pool:                      # all at once; for the time of one reading alone take --jobs 1 on a quiet computer
        run = {name: [pool.submit(browser, name, a.page, p, False) for p in parts] for name in a.browsers}
        hands = {name: pool.submit(browser, name, a.page, every[:a.by_hand], True) for name in a.browsers if a.by_hand}
        big = [] if a.no_full else [pool.submit(full, p) for p in parts]
        for name in a.browsers:
            got = [f.result() for f in run[name]]
            ms, wait, rest = sorted(t for g in got for t in g[1]), sorted(g[2] for g in got), ''
            if a.by_hand:
                got.append(hands[name].result())
                same1, same10, n = got[-1][3]
                rest = f'   {same1} of {n} the same first, {same10} the same ten'
            row(f'mini, {name} {got[0][5]}'[:27], [g[0] for g in got[:len(parts)]], f'{ms[len(ms) // 2]:>12.0f}{ms[int(len(ms) * .95)]:>13.0f}{wait[len(wait) // 2]:>17.0f}{rest}')
            for t in {t for g in got for t in g[4]}:
                failed = True
                print('   trouble:', t)
        if big:
            row('full model, models/zh.onnx', [f.result() for f in big])
    if a.out:
        a.out.write_text(''.join(json.dumps({'char': c, **{k: ''.join(v[i]) for k, v in answers.items()}}, ensure_ascii=False) + '\n' for i, (c, _) in enumerate(every)), encoding='utf-8')
    sys.exit(failed)


if __name__ == '__main__':
    main()
