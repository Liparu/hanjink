"""One engine over one part of the drawings; run.py starts it. python -I worker.py ENGINE:CLASS SET PART PARTS OUT"""
import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ink  # noqa: E402
from engines import LEVEL1, variants  # noqa: E402
from tasks import ALIKE, drawings  # noqa: E402

engine, name, part, parts, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
module, kind = engine.split(":")
reader = getattr(importlib.import_module("engines." + module), kind)()
same = variants() if reader.script == "zh" else ALIKE
rounded = lambda v: v and [round(x, 3) if isinstance(x, float) else x for x in v]
rows, took = [], []
for char, id_, dropped, strokes, expected in drawings(name, part, parts):
    t = time.perf_counter()
    top = reader.candidates(strokes)
    took.append(time.perf_counter() - t)
    row = [id_, dropped, "".join(c for c, _ in top)]
    if name in ("samples", "all"):
        row.append("".join(c for c, _ in reader.candidates(strokes, LEVEL1)))
        if expected:
            row.append({e: rounded(reader.judge(strokes, e, {e} | same.get(e, set()))) for e in expected})
    rows.append(row)
took.sort()
tmp = out.with_suffix(".tmp")
with tmp.open("w", encoding="utf-8") as f:
    json.dump({"ms": round(1000 * took[len(took) // 2], 2)}, f)
    for r in rows:
        f.write("\n" + json.dumps(r, ensure_ascii=False))
tmp.rename(out)
