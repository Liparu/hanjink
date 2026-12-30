"""Strokes for the phone, and its answers back into the form of the other engines.

    python convert.py out samples ink.jsonl              # or: japanese, traditional, all
    python convert.py in samples mlkit answers.jsonl     # writes ../answers/samples/mlkit.jsonl.gz
"""
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engines import LEVEL1, chinese, variants  # noqa: E402
from tasks import drawings  # noqa: E402

way, name, *rest = sys.argv[1:]
if way == "out":
    with open(rest[0], "w", encoding="utf-8") as f:
        for _, id_, dropped, strokes, _ in drawings(name):
            x0, y0 = min(p[0] for s in strokes for p in s), min(p[1] for s in strokes for p in s)
            f.write(json.dumps([[id_, dropped], [[[round(x - x0, 1), round(y - y0, 1)] for x, y in s] for s in strokes]], separators=(",", ":")) + "\n")
else:
    key, file = rest
    expected = {(id_, dropped): e for _, id_, dropped, _, e in drawings(name)}
    same, rows, took = variants(), [], []
    for line in open(file, encoding="utf-8"):
        (id_, dropped), found, ms = json.loads(line)
        took.append(ms)
        if name != "japanese":
            found = [(t, s) for t, s in found if len(t) == 1 and chinese(t)]
        one = list(dict.fromkeys(t for t, _ in found if len(t) == 1))  # answers of several characters are left out, which only helps the engine
        row = [id_, dropped, "".join(one[:10])]
        if name in ("samples", "all"):
            row.append("".join([c for c in one if c in LEVEL1][:10]))
            if expected[id_, dropped]:
                score = {}
                for t, s in found:
                    if len(t) == 1 and s is not None:
                        score.setdefault(t, -s)  # ML Kit: lower is better
                judge = {}
                for e in expected[id_, dropped]:
                    own = [s for t, s in score.items() if t in {e} | same.get(e, set())]
                    other = [s for t, s in score.items() if t not in {e} | same.get(e, set())]
                    judge[e] = [round(max(own) - max(other), 3) if other else 1e3, None] if own else None
                row.append(judge)
        rows.append(row)
    missing = set(expected) - {(r[0], r[1]) for r in rows}
    if missing:
        sys.exit(f"{len(missing)} drawings without an answer, e.g. {sorted(missing, key=str)[:3]}")
    out = Path(__file__).resolve().parents[1] / "answers" / name / f"{key}.jsonl.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(out, "wb", mtime=0) as f:
        f.write("\n".join([json.dumps({"ms": sorted(took)[len(took) // 2]}), *(json.dumps(r, ensure_ascii=False) for r in rows)]).encode())
    if name == "all":
        from run import shrink
        shrink(key)
