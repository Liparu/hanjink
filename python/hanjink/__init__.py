"""Handwritten Chinese and Japanese characters, read from pen strokes.

    import hanjink
    hanjink.recognize(strokes, "zh")        # [("千", 0.98), ("干", 0.01), ...]
    hanjink.check(strokes, "干", "zh")      # {"ok": False, "reason": "other", "looks_like": "千", ...}

strokes: a list of strokes, each a list of points (x, y). y grows downwards; any unit, size and position will do.
The order and the direction of the strokes play no part.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

__all__ = ["Recognizer", "recognize", "check"]
__version__ = "0.1.0"

ort.disable_telemetry_events()  # ONNX Runtime can report its use to its maker; here nothing is sent

_NEAR = 0.2 / 57  # points closer than this share of the drawing's longer side add nothing to the picture


def _models():
    here = Path(__file__).resolve().parent
    for folder in (os.environ.get("HANJINK_MODELS"), here / "models", here.parents[1] / "models"):
        if folder and Path(folder).is_dir():
            return Path(folder)
    raise FileNotFoundError("no models folder; pass Recognizer(script, folder=...) or set HANJINK_MODELS")


def pack(strokes):
    """strokes -> points (1, n, 2) and the stroke number of each point (1, n), or None when nothing is written"""
    strokes = [[(float(p[0]), float(p[1])) for p in s] for s in strokes if len(s)]
    if not strokes:
        return None
    xs, ys = [p[0] for s in strokes for p in s], [p[1] for s in strokes for p in s]
    near = max(max(xs) - min(xs), max(ys) - min(ys)) * _NEAR
    points, number = [], []
    for i, s in enumerate(strokes):
        last = None
        for j, p in enumerate(s):
            if last is None or j == len(s) - 1 or abs(p[0] - last[0]) >= near or abs(p[1] - last[1]) >= near:
                points.append(p)
                number.append(i)
                last = p
    # moved to zero before the numbers become 32-bit, so that large coordinates keep their detail
    return (np.array(points) - [min(xs), min(ys)]).astype(np.float32)[None], np.array(number, np.int64)[None]


class Recognizer:
    """One script: 'zh' (simplified Chinese), 'zh-tw' (traditional Chinese) or 'ja' (Japanese)."""

    def __init__(self, script="zh", folder=None, threads=1):
        folder = Path(folder) if folder else _models()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(folder / f"{script}.onnx"), options, providers=["CPUExecutionProvider"])
        self.meta = json.loads((folder / f"{script}.json").read_text(encoding="utf-8"))
        self.script, self.chars = script, self.meta["chars"]
        self.index = {c: i for i, c in enumerate(self.chars)}

    def _run(self, packed, expected=0):
        return [v[0] for v in self.net.run(None, {"points": packed[0], "stroke": packed[1], "expected": np.array([expected], np.int64)})]

    def _reason(self, expected, other, margin, complete, strictness):
        limit = self.meta["thresholds"][f"{strictness}%"]
        least = 0.0 if other in limit["strict"].get(expected, "") else limit["margin"]
        return "other" if margin < least else "incomplete" if complete < limit["complete"] else None

    def recognize(self, strokes, count=10, only=None):
        """The most probable characters: [(character, probability), ...]. `only`: choose just from these characters."""
        packed = pack(strokes)
        if packed is None:
            return []
        scores = self._run(packed)[0].astype(np.float64)
        pick = np.arange(len(self.chars)) if only is None else np.array(sorted({self.index[c] for c in only if c in self.index}), int)
        if not len(pick):
            return []
        p = np.exp(scores[pick] - scores[pick].max())
        p /= p.sum()
        return [(self.chars[pick[i]], float(p[i])) for i in np.argsort(-p, kind="stable")[:count]]

    def check(self, strokes, expected, strictness=2):
        """Is this drawing the expected character, whole and correct?

        strictness: 1, 2 or 5 = about how many of a hundred right drawings get questioned.
        Returns a dict:
          ok          True, False, or None when the model does not know the expected character
          reason      None, 'other' (it looks like another character), 'incomplete' (something is missing),
                      'empty' (nothing is written) or 'unknown'
          looks_like  another character that is more probable than the expected one, else None;
                      with ok True the drawing passes, but could be read either way
          margin      how far the expected character is ahead of the best other one (log-probabilities)
          complete    how surely the drawing is the whole expected character (higher is surer)
        """
        out = {"ok": None, "reason": "unknown", "looks_like": None, "margin": None, "complete": None}
        if expected not in self.index:
            return out
        packed = pack(strokes)
        if packed is None:
            return {**out, "ok": False, "reason": "empty"}
        _, other, margin, complete = self._run(packed, self.index[expected])
        other, margin, complete = self.chars[int(other)], float(margin), float(complete)
        reason = self._reason(expected, other, margin, complete, strictness)
        return {"ok": reason is None, "reason": reason, "looks_like": other if margin < 0 or reason == "other" else None, "margin": margin, "complete": complete}


_loaded = {}


def _get(script):
    if script not in _loaded:
        _loaded[script] = Recognizer(script)
    return _loaded[script]


def recognize(strokes, script="zh", count=10, only=None):
    """See Recognizer.recognize. The model of a script loads at the first call."""
    return _get(script).recognize(strokes, count, only)


def check(strokes, expected, script="zh", strictness=2):
    """See Recognizer.check."""
    return _get(script).check(strokes, expected, strictness)


def main():
    """hanjink zh strokes.json [expected character]"""
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: hanjink SCRIPT STROKES.json [EXPECTED CHARACTER]")
    script, file, *expected = sys.argv[1:]
    strokes = json.loads(Path(file).read_text(encoding="utf-8"))
    print(json.dumps(check(strokes, expected[0], script) if expected else recognize(strokes, script), ensure_ascii=False))
