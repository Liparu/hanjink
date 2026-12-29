"""HanziLookupJS (GPL-3.0): compares strokes with templates in the written order. Two data sets ship with it.

Its own drawing board takes a point at most every 50 ms and never the same one twice; densely sampled strokes break the matching.
The spacing of 8 of its 256 pixels was the best of six (4 to 25) on other writers, not on the test set."""
from . import Node, fit


def sparse(stroke, step=8):
    out = [stroke[0]]
    for p in stroke[1:-1]:
        if (p[0] - out[-1][0]) ** 2 + (p[1] - out[-1][1]) ** 2 >= step * step:
            out.append(p)
    if stroke[-1] != out[-1]:
        out.append(stroke[-1])
    return out if len(out) > 1 else out * 2  # a stroke of a single point stops the library


class Engine(Node):
    title, where, script_file = "HanziLookupJS, mmah", "github.com/gugray/HanziLookupJS", "hanzilookup.mjs"
    name = "mmah"

    def __init__(self):
        super().__init__(self.name)

    def all(self, strokes):
        return super().all([sparse(s) for s in fit(strokes, 256, 20)])


class Orig(Engine):
    title, name = "HanziLookupJS, orig", "orig"
