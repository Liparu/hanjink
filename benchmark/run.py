"""The whole comparison in one command:  python benchmark/run.py

Without options it takes the stored answers (answers/) and prints the tables, so everybody can recount them.

    python benchmark/fetch.py                       # test sets and the other engines, into benchmark/data
    python benchmark/run.py --fresh hanjink ppocr   # let these engines answer again; --fresh alone means all
    python benchmark/run.py --fresh --set all       # all 224,590 drawings of the competition set
"""
import argparse
import gzip
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from engines import variants, variants_tw  # noqa: E402
from tasks import ALIKE, table  # noqa: E402

# key: worker, title, where it comes from
CHINESE = {
    "hanjink": ("hanjink:Engine", "**hanjink** (this repository)", ""),
    "mlkit": (None, "Google ML Kit Digital Ink, zh-Hani-CN", "https://developers.google.com/ml-kit/vision/digital-ink-recognition"),
    "mlkit-area": (None, "the same, told the size of the writing area", ""),
    "ppocr": ("ppocr:Engine", "PP-OCRv6 medium", "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx"),
    "hanzilookup-mmah": ("hanzilookup:Engine", "HanziLookupJS, data `mmah`", "https://github.com/gugray/HanziLookupJS"),
    "hanzilookup-orig": ("hanzilookup:Orig", "HanziLookupJS, data `orig`", "https://github.com/gugray/HanziLookupJS"),
    "cnn_chinese_hw": ("mcyph:Engine", "cnn_chinese_hw", "https://github.com/mcyph/cnn_chinese_hw"),
}
TRADITIONAL = {
    "hanjink-zh-tw": ("hanjink:Traditional", "**hanjink** (this repository)", ""),
    "mlkit-tw": (None, "Google ML Kit Digital Ink, zh-Hani-TW", CHINESE["mlkit"][2]),
    "mlkit-tw-area": (None, "the same, told the size of the writing area", ""),
    "mlkit-hk": (None, "Google ML Kit Digital Ink, zh-Hani-HK", CHINESE["mlkit"][2]),
    "mlkit-hk-area": (None, "the same, told the size of the writing area", ""),
    "ppocr-tw": ("ppocr:Engine", "PP-OCRv6 medium", CHINESE["ppocr"][2]),
}
JAPANESE = {
    "hanjink-ja": ("hanjink:Japanese", "**hanjink** (this repository)", ""),
    "mlkit-ja": (None, "Google ML Kit Digital Ink, ja", CHINESE["mlkit"][2]),
    "mlkit-ja-area": (None, "the same, told the size of the writing area", ""),
    "lt8": ("lt8:Engine", "LT8 japanese-handwriting-onnx", "https://huggingface.co/LT8/japanese-handwriting-onnx"),
    "mini-kanji": ("minikanji:Engine", "mini-kanji", "https://github.com/ynishi2014/mini-kanji"),
}


def store(name, key):
    return HERE / "answers" / name / f"{key}.jsonl.gz"


def answer(name, key, worker, jobs):
    work = HERE / "work" / name / key
    work.mkdir(parents=True, exist_ok=True)
    parts = 60 if name in ("samples", "all") else 4
    files = [work / f"{i}.jsonl" for i in range(parts)]

    def one(i):
        if not files[i].exists():
            subprocess.run([sys.executable, "-I", str(HERE / "worker.py"), worker, name, str(i), str(parts), str(files[i])], check=True)
        return files[i].read_text(encoding="utf-8").splitlines()
    with ThreadPoolExecutor(jobs) as pool:
        out = list(pool.map(one, range(parts)))
    ms = float(np.median([json.loads(o[0])["ms"] for o in out]))
    store(name, key).parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(store(name, key), "wb", mtime=0) as f:
        f.write("\n".join([json.dumps({"ms": ms}), *(line for o in out for line in o[1:])]).encode())
    for f in files:
        f.unlink()
    if name == "all":
        shrink(key)


def whole():
    """[(drawing, character), ...] of the whole competition set"""
    chars = json.loads(gzip.decompress((HERE / "samples" / "casia2013.json.gz").read_bytes()))
    return [(f"{w}/{i}", c) for w, line in chars.items() for i, c in enumerate(line)]


def shrink(key):
    """Of the whole set only the place of the right character is kept (0 to 9, - when it is not among ten): all characters, then the 3,755."""
    ms, a = load("all", key)
    same = variants()
    places = [[place(a[id_, None][column], {c} | same.get(c, set())) for id_, c in whole()] for column in (2, 3)]
    with gzip.GzipFile(store("all", key), "wb", mtime=0) as f:
        f.write("\n".join([json.dumps({"ms": ms}), *("".join("-" if p > 9 else str(p) for p in row) for row in places)]).encode())


def load(name, key):
    if not store(name, key).exists():
        return None, {}
    head, *rows = gzip.decompress(store(name, key).read_bytes()).decode().split("\n")
    rows = [json.loads(r) for r in rows]
    return json.loads(head)["ms"], {(r[0], r[1]): r for r in rows}


def percent(x):
    return "–" if x is None or x != x else f"{100 * x:.1f}"


def place(top, right):
    return next((i for i, c in enumerate(top) if c in right), 99)


def line(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def link(title, where):
    return f"[{title}]({where})" if where else title


def recognition(name, labels, engines, same):
    """first, in five, in ten: with the choice limited to the 3,755 characters of the test, and over all characters of an engine"""
    out = [line(["Engine", "first of 3,755", "in 5", "in 10", "worst / median / best writer", "first of all it knows", "in 5", "in 10", "ms"]), line(["---"] + ["---:"] * 8)]
    for key, (_, title, where) in engines.items():
        if not store(name, key).exists():
            continue
        if name == "all":
            head, *rows = gzip.decompress(store(name, key).read_bytes()).decode().split("\n")
            ms, places = json.loads(head)["ms"], [[99 if p == "-" else int(p) for p in row] for row in rows]
        else:
            ms, a = load(name, key)
            places = [[place(a[id_, None][column], {c} | same.get(c, set())) for id_, c in labels] for column in (2, 3)]
        every, limited = ([percent((np.array(p) < k).mean()) for k in (1, 5, 10)] for p in places)
        writers = defaultdict(list)
        for (id_, _), x in zip(labels, places[1]):
            writers[id_.split("/")[0]].append(x < 1)
        w = sorted(np.mean(v) for v in writers.values())
        out.append(line([link(title, where), *limited, f"{percent(w[0])} / {percent(w[len(w) // 2])} / {percent(w[-1])}", *every, f"{ms:.0f}" if ms else "–"]))
    return out


def lead(labels):
    """how far two engines are apart on the whole set with the choice limited to the 3,755, and how much that depends on who happened to write"""
    writer = np.unique([i.split("/")[0] for i, _ in labels], return_inverse=True)[1]
    many = np.bincount(writer)
    pick = np.random.default_rng(1).integers(0, len(many), (200000, len(many)))
    out = []
    for other, title in (("mlkit", "Google ML Kit"), ("mlkit-area", "Google ML Kit told the size of the writing area")):
        if not all(store("all", k).exists() for k in ("hanjink", other)):
            continue
        a, b = (np.array([99 if c == "-" else int(c) for c in gzip.decompress(store("all", k).read_bytes()).decode().split("\n")[2]]) for k in ("hanjink", other))
        out += ["", f"With the choice limited to the 3,755 characters, hanjink against {title}:", "",
                line(["", "hanjink", "Google", "difference in points", "95% writer-bootstrap confidence interval", "writers with whom hanjink / Google is ahead"]), line(["---"] + ["---:"] * 5)]
        for name, k in (("first", 1), ("in 5", 5)):
            gain = np.bincount(writer, (a < k) * 1.0 - (b < k))
            low, high = np.percentile(100 * gain[pick].sum(1) / many[pick].sum(1), (2.5, 97.5))
            out.append(line([name, f"{100 * (a < k).mean():.2f}", f"{100 * (b < k).mean():.2f}", f"{100 * gain.sum() / many.sum():+.2f}", f"{low:+.2f} to {high:+.2f}", f"{(gain > 0).sum()} / {(gain < 0).sum()}"]))
    return out


def checking(engines, same):
    """a character against the one it should be"""
    rows = table("check")
    kinds = np.array([r[2] for r in rows])
    is_right, swap, missing = np.isin(kinds, ["right"]), kinds == "swap", kinds == "missing"
    simple = [line(["Engine", "questioned when the expected one is not", "right, questioned", "swaps caught", "missing stroke caught"]), line(["---", "---", "---:", "---:", "---:"])]
    curve = [line(["Engine", "swaps caught at 1 %", "at 2 %", "at 5 %", "missing stroke caught at 1 %", "at 2 %", "at 5 %"]), line(["---"] + ["---:"] * 6)]
    own = []
    for key, (_, title, where) in engines.items():
        _, a = load("samples", key)
        if not a:
            continue
        r = [a[id_, int(d) if d else None] for id_, _, _, _, d in rows]
        p = np.array([place(x[2], {e} | same.get(e, set())) for x, (_, _, _, e, _) in zip(r, rows)])
        for k in (1, 3):
            q = p >= k
            simple.append(line([link(title, where) if k == 1 else "", "first" if k == 1 else f"among the first {k}", *(percent(q[m].mean()) for m in (is_right, swap, missing))]))
        j = [x[4].get(e) if len(x) > 4 else None for x, (_, _, _, e, _) in zip(r, rows)]
        if any(v is not None for v in j):
            m = np.array([v[0] if v else -np.inf for v in j])
            cells = []
            for kind in (swap, missing):
                for share in (0.01, 0.02, 0.05):
                    limit = np.sort(m[is_right])[int(share * is_right.sum())]
                    cells.append(percent((m[kind] < limit).mean()) if np.isfinite(limit) else "–")
            if set(cells) != {"–"}:
                curve.append(line([link(title, where), *cells]))
        if any(v and len(v) > 2 for v in j):
            own = [line(["Strictness", "right, questioned", "right look-alikes, questioned", "swaps caught", "swaps named as another character", "missing stroke caught"]), line(["---"] + ["---:"] * 5)]
            for s in ("1", "2", "5"):
                q = np.array([v[2][s] or "" if v else "unknown" for v in j])
                own.append(line([s, *(percent((q[k] != "").mean()) for k in (is_right, kinds == "right-lookalike", swap)), percent((q[swap] == "other").mean()), percent((q[missing] != "").mean())]))
    return simple, curve, own


def japanese(engines):
    labels = defaultdict(list)
    for s, id_, char in table("japanese"):
        labels[id_.split("/")[1][:8] if s == "kana" else s].append((id_, char))
    title = {"native": "kanji, one native writer", "learner": "kanji, one learner", "hiragana": "hiragana, 5 people", "katakana": "katakana, 5 people"}
    out = [line(["Engine", *(h for s in labels for h in (f"{title[s]} ({len(labels[s])}): first", "in 5")), "ms"]), line(["---"] + ["---:"] * (2 * len(labels) + 1))]
    for key, (_, title, where) in engines.items():
        ms, a = load("japanese", key)
        if not a:
            continue
        cells = []
        for s in labels:
            p = np.array([place([x for x in a[id_, None][2] if "\u3041" <= x <= "\u30fc" or x >= "\u3400"], {c} | ALIKE.get(c, set())) for id_, c in labels[s]])
            cells += [percent((p < k).mean()) for k in (1, 5)]
        out.append(line([link(title, where), *cells, f"{ms:.0f}" if ms else "–"]))
    return out if len(out) > 2 else []


def traditional(engines):
    labels, same = {k: [] for k in ("pen", "pictures, common characters", "pictures, rare characters")}, variants_tw()
    rare = set(json.loads((HERE.parent / "models" / "zh-tw.json").read_text(encoding="utf-8"))["rare"])
    for s, id_, char in table("traditional"):
        labels["pen" if s == "pen" else "pictures, rare characters" if char in rare else "pictures, common characters"].append((id_, char))
    out = [line(["Engine", *(h for s, v in labels.items() for h in (f"{s} ({len(v):,}): first", "in 5")), "ms"]), line(["---"] + ["---:"] * (2 * len(labels) + 1))]
    for key, (_, title, where) in engines.items():
        ms, a = load("traditional", key)
        if a:
            cells = []
            for v in labels.values():
                p = np.array([place(a[id_, None][2], {c} | same.get(c, set())) for id_, c in v])
                cells += [percent((p < k).mean()) for k in (1, 5)]
            out.append(line([link(title, where), *cells, f"{ms:.0f}" if ms else "–"]))
    return out if len(out) > 2 else []


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--fresh", nargs="*", metavar="ENGINE", help="let the engines answer again: " + ", ".join(k for k, v in {**CHINESE, **TRADITIONAL, **JAPANESE}.items() if v[0]))
    a.add_argument("--set", choices=["samples", "all"], default="samples")
    a.add_argument("--jobs", type=int, default=4)
    a = a.parse_args()
    if a.fresh is not None:
        every = {k: v[0] for k, v in {**CHINESE, **TRADITIONAL, **JAPANESE}.items() if v[0]}  # Google's answers come from a phone: mlkit/README.md
        for key in a.fresh or every:
            answer("japanese" if key in JAPANESE else "traditional" if key in TRADITIONAL else a.set, key, every[key], a.jobs)
            print("answered:", key, file=sys.stderr, flush=True)
    same = variants()
    out = ["# Results", "", "Made by `python benchmark/run.py`. How it is measured and what the numbers do not say: [README.md](README.md). All numbers but the times are per cent.", "",
           "## Recognizing: 3,600 drawings, 60 writers", "", *recognition("samples", [tuple(r) for r in table("recognize")], CHINESE, same)]
    if any(store("all", k).exists() for k in CHINESE):
        out += ["", "## Recognizing: the whole competition set, 224,590 drawings, 60 writers", "", *recognition("all", whole(), CHINESE, same), *lead(whole())]
    simple, curve, own = checking(CHINESE, same)
    kinds = [r[2] for r in table("check")]
    out += ["", "## Checking a character against the one it should be", "", f"{kinds.count('right'):,} right drawings, {kinds.count('swap'):,} drawings of a look-alike (未 for 末), {kinds.count('missing'):,} right drawings with one stroke taken away.", "",
            "By the ranked list alone, for every engine the same way:", "", *simple, "", "By the lead of the expected character over the best other one, for engines that give scores; the threshold is set so that this share of right drawings is questioned:", "", *curve,
            "", "`check` as it ships, with both of its thresholds, which were chosen on other writers:", "", *own]
    tw = traditional(TRADITIONAL)
    if tw:
        out += ["", "## Traditional characters", "", *tw, "", "A program made the strokes of the pictures, so their order and direction are not those of the hand. Google's recognizer depends on both, and its numbers for pictures do not say how well it reads: [README.md](README.md#traditional-and-japanese-beside-google)."]
    ja = japanese(JAPANESE)
    if ja:
        out += ["", "## Japanese", "", *ja]
    text = "\n".join(out) + "\n"
    (HERE / "RESULTS.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
