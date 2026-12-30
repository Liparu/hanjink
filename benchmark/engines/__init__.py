"""Every engine answers through one of two classes: Dense gives a score to each of its characters, Listed returns a ranked list."""
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
LEVEL1 = {bytes((r, c)).decode("gb2312") for r in range(0xB0, 0xD8) for c in range(0xA1, 0xFF) if not (r == 0xD7 and c > 0xF9)}  # the 3,755 characters of the test


def chinese(c):
    """whether it is a Chinese character; letters, digits, signs, kana and loose radicals (⺮) are left out of every answer in the Chinese tables"""
    return "\u3400" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff" or c >= "\U00020000"


def variants():
    """simplified character -> its traditional forms (OpenCC); reading one of them counts as right for every engine"""
    out = {}
    for line in (DATA / "opencc" / "STCharacters.txt").read_text(encoding="utf-8").splitlines():
        a, _, b = line.partition("\t")
        out[a] = set(b.split())
    return out


def variants_tw():
    """character -> its other forms, simplified ones included (OpenCC), and the characters drawn the same way; reading one of them counts as right"""
    groups = ["日曰", "朓脁", "朐胊", "胄冑", "朏胐", "脧朘", "棟楝", "痲痳", "喦嵒", "壿墫"]
    for name in ("STCharacters", "TWVariants", "HKVariants"):
        for line in (DATA / "opencc" / f"{name}.txt").read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                a, _, b = line.partition("\t")
                groups += [a + c for c in b.split()]
    out = {}
    for g in groups:
        for c in g:
            out.setdefault(c, set()).update(set(g) - {c})
    return out


class Engine:
    title = where = ""      # name in the table and where it comes from
    script = "zh"

    def candidates(self, strokes, only=None):
        """[(character, score), ...], best first"""
        raise NotImplementedError

    def judge(self, strokes, expected, same):
        """[how far the expected character is ahead of the best other one, completeness or None]; None when it cannot tell"""
        raise NotImplementedError


class Dense(Engine):
    chars = ()

    def scores(self, strokes):
        raise NotImplementedError

    def _scores(self, strokes):
        if getattr(self, "_last", (None,))[0] is not strokes:
            self._last = strokes, np.asarray(self.scores(strokes), np.float64)
        return self._last[1]

    def _scores_of_characters(self, strokes):
        if self.script == "ja":
            return self._scores(strokes)
        if not hasattr(self, "_chinese"):
            self._chinese = np.array([chinese(c) for c in self.chars])
        return np.where(self._chinese, self._scores(strokes), -np.inf)

    def candidates(self, strokes, only=None):
        s = self._scores_of_characters(strokes)
        if only is not None:
            if getattr(self, "_mask", (None,))[0] is not only:
                self._mask = only, np.array([c in only for c in self.chars])
            s = np.where(self._mask[1], s, -np.inf)
        return [(self.chars[i], float(s[i])) for i in np.argsort(-s, kind="stable")[:10]]

    def judge(self, strokes, expected, same):
        if not hasattr(self, "index"):
            self.index = {c: i for i, c in enumerate(self.chars)}
        s, own = self._scores_of_characters(strokes), [self.index[c] for c in same if c in self.index]
        if not own:
            return None
        rest = s.copy()
        rest[own] = -np.inf
        return [float(s[own].max() - rest.max()), None]


class Listed(Engine):
    def __init__(self):
        self.last = (None, None)

    def all(self, strokes):
        raise NotImplementedError

    def _all(self, strokes):
        if self.last[0] is not strokes:
            self.last = strokes, [(c, s) for c, s in self.all(strokes) if self.script == "ja" or chinese(c)]
        return self.last[1]

    def candidates(self, strokes, only=None):
        return [(c, s) for c, s in self._all(strokes) if only is None or c in only][:10]

    def judge(self, strokes, expected, same):
        found = self._all(strokes)
        own, rest = ([s for c, s in found if (c in same) == mine and s is not None] for mine in (True, False))
        return [own[0] - rest[0] if rest else 1e3, None] if own else None


class Node(Listed):
    """an engine in JavaScript: one JSON line in, one out"""
    script_file = ""

    def __init__(self, *args):
        super().__init__()
        self.process = subprocess.Popen(["node", str(HERE / "engines" / self.script_file), str(DATA), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")

    def all(self, strokes):
        self.process.stdin.write(json.dumps(strokes) + "\n")
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline())


def fit(strokes, size, margin):
    """the drawing in a square board, its longer side from margin to size - margin"""
    p = [q for s in strokes for q in s]
    x0, x1, y0, y1 = min(q[0] for q in p), max(q[0] for q in p), min(q[1] for q in p), max(q[1] for q in p)
    k = (size - 2 * margin) / max(x1 - x0, y1 - y0, 1e-6)
    return [[[(x - (x0 + x1) / 2) * k + size / 2, (y - (y0 + y1) / 2) * k + size / 2] for x, y in s] for s in strokes]


def picture(strokes, size, margin, width, zoom=4):
    """black strokes with round ends on white, drawn larger and scaled down"""
    from PIL import Image, ImageDraw
    image = Image.new("L", (size * zoom, size * zoom), 255)
    draw, r = ImageDraw.Draw(image), width * zoom / 2
    for s in fit(strokes, size, margin):
        q = [(x * zoom, y * zoom) for x, y in s]
        draw.line(q * 2 if len(q) == 1 else q, fill=0, width=int(width * zoom), joint="curve")
        for x, y in (q[0], q[-1]):
            draw.ellipse((x - r, y - r, x + r, y + r), fill=0)
    return np.asarray(image.resize((size, size), Image.LANCZOS))


def session(file, arena=True):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    o.enable_cpu_mem_arena = arena
    return ort.InferenceSession(str(file), o, providers=["CPUExecutionProvider"])
