"""Do the Python and the JavaScript library give the same answers?  python tests/same.py drawings.jsonl [how many]

drawings.jsonl: one {"char": "千", "strokes": [...]} per line, as demo/collect.html saves it or benchmark/ink.py prints it."""
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from inkji import Recognizer  # noqa: E402

reader = Recognizer("zh", ROOT / "models")
drawings = [d for d in map(json.loads, open(sys.argv[1], encoding="utf-8")) if d["char"] in reader.index]
random.seed(1)
drawings = random.sample(drawings, min(int(sys.argv[2]) if len(sys.argv) > 2 else 200, len(drawings)))
for d in drawings:  # against its own character, against another one, and with a stroke missing
    d["against"] = [d["char"], reader.recognize(d["strokes"], 2)[1][0]]
answers = subprocess.run(["node", str(ROOT / "tests" / "same.mjs")], input="\n".join(json.dumps(d) for d in drawings), capture_output=True, text=True, encoding="utf-8", check=True).stdout.splitlines()
assert len(answers) == len(drawings)
same = checks = 0
largest = 0.0
for d, a in zip(drawings, map(json.loads, answers)):
    mine = reader.recognize(d["strokes"])
    same += [c for c, _ in mine] == [x["char"] for x in a["found"]]
    largest = max([largest, *(abs(p - x["probability"]) for (_, p), x in zip(mine, a["found"]))])
    for strokes, group in ((d["strokes"], "whole"), (d["strokes"][1:], "less")):
        for char, x in zip(d["against"], a[group]):
            m = reader.check(strokes, char)
            checks += (m["ok"], m["reason"], m["looks_like"]) == (x["ok"], x["reason"], x["looksLike"])
            if m["margin"] is not None:
                largest = max(largest, abs(m["margin"] - x["margin"]), abs(m["complete"] - x["complete"]))
print(f"{len(drawings)} drawings: the same ten characters in {same}, the same verdict in {checks} of {4 * len(drawings)} checks, largest difference of a number {largest:.1g}")
sys.exit(same < len(drawings) or checks < 4 * len(drawings))
