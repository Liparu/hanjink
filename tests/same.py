"""Do the libraries give the same answers?  python tests/same.py drawings.jsonl [zh|zh-tw|ja] [how many] [js|rust ...]

drawings.jsonl: one {"char": "千", "strokes": [...]} per line, as demo/collect.html saves it or benchmark/ink.py prints it."""
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from hanjink import Recognizer  # noqa: E402

file, *rest = sys.argv[1:]
script = rest.pop(0) if rest and rest[0] in ("zh", "zh-tw", "ja") else "zh"
many = int(rest.pop(0)) if rest and rest[0].isdigit() else 200
reader = Recognizer(script, ROOT / "models")
drawings = [d for d in map(json.loads, open(file, encoding="utf-8")) if d["char"] in reader.index]
random.seed(1)
drawings = random.sample(drawings, min(many, len(drawings)))
for d in drawings:  # against its own character, against another one, and with a stroke missing
    d["against"] = [d["char"], reader.recognize(d["strokes"], 2)[1][0]]
others = {"js": ["node", str(ROOT / "tests" / "same.mjs"), script], "rust": ["cargo", "run", "--release", "-q", "--manifest-path", str(ROOT / "rust" / "Cargo.toml"), "--example", "same", "--", script]}
lines = "\n".join(json.dumps(d) for d in drawings)
running = {k: subprocess.Popen(others[k], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8") for k in rest or others}
mine = [(reader.recognize(d["strokes"]), [[reader.check(s, c) for c in d["against"]] for s in (d["strokes"], d["strokes"][1:])]) for d in drawings]
bad = 0
for name, process in running.items():
    answers = process.communicate(lines)[0].splitlines()
    assert len(answers) == len(drawings), name
    same = checks = 0
    largest = 0.0
    for (found, verdicts), a in zip(mine, map(json.loads, answers)):
        same += [c for c, _ in found] == [x["char"] for x in a["found"]]
        largest = max([largest, *(abs(p - x["probability"]) for (_, p), x in zip(found, a["found"]))])
        for m, x in zip(verdicts[0] + verdicts[1], a["whole"] + a["less"]):
            checks += (m["ok"], m["reason"], m["looks_like"]) == (x["ok"], x["reason"], x["looksLike"])
            if m["margin"] is not None:
                largest = max(largest, abs(m["margin"] - x["margin"]), abs(m["complete"] - x["complete"]))
    print(f"{name} against python, {len(drawings)} drawings: the same ten characters in {same}, the same verdict in {checks} of {4 * len(drawings)} checks, largest difference of a number {largest:.1g}")
    bad += same < len(drawings) or checks < 4 * len(drawings)
sys.exit(bad > 0)
