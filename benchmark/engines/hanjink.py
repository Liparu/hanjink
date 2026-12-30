"""This repository's own library, as its README says."""
import sys

import numpy as np

from . import HERE, Dense

sys.path.insert(0, str(HERE.parent / "python"))
from hanjink import Recognizer, pack  # noqa: E402


class Engine(Dense):
    title, where = "hanjink", "this repository"

    def __init__(self, script="zh"):
        self.script, self.own = script, Recognizer(script)
        self.chars = self.own.chars

    def scores(self, strokes):
        return self.own._run(pack(strokes))[0]

    def judge(self, strokes, expected, same):
        own = self.own
        if expected not in own.index:
            return None
        _, other, margin, complete = own._run(pack(strokes), own.index[expected])
        found = own.chars[int(other)], float(margin), float(complete)
        return [*found[1:], {s: own._reason(expected, *found, s) for s in (1, 2, 5)}]


class Traditional(Engine):
    title = "hanjink zh-tw"

    def __init__(self):
        super().__init__("zh-tw")


class Japanese(Engine):
    title = "hanjink ja"

    def __init__(self):
        super().__init__("ja")
