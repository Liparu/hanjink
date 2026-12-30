"""What is measured on: the fixed lists in samples/ and whole sets."""
from collections import defaultdict
from pathlib import Path

import ink

SAMPLES = Path(__file__).resolve().parent / "samples"
# Japanese: one drawing, several characters; without a frame around it nobody can tell a small kana from a large one either
ALIKE = {a: set(g) - {a} for g in ("へヘ べベ ぺペ ロ口 ニ二 カヵ力 エェ工 タ夕 ハ八 ー一 リり あぁ いぃ うぅ えぇ おぉ つっ やゃ ゆゅ よょ わゎ "
                                   "アァ イィ ウゥ オォ ツッ ヤャ ユュ ヨョ ワヮ ケヶ").split() for a in g}


def table(name):
    lines = (SAMPLES / f"{name}.tsv").read_text(encoding="utf-8").splitlines()[1:]
    return [line.split("\t") for line in lines]


def drawings(name, part=0, parts=1):
    """(character, id, left-out stroke or None, strokes, characters to check against), every parts-th writer from part on"""
    if name == "japanese":
        every = [i for s in ("native", "learner", "kana") for i in ink.SETS[s]()]
        for i in every[part::parts]:
            yield i.char, i.id, None, i.strokes, []
        return
    if name == "traditional":
        for i in list(ink.traditional())[part::parts]:
            yield i.char, i.id, None, i.strokes, []
        return
    want = defaultdict(set)
    if name == "samples":
        for id_, _ in table("recognize"):
            want[id_, None]
        for id_, _, _, expected, dropped in table("check"):
            want[id_, int(dropped) if dropped else None].add(expected)
        by = defaultdict(list)
        for (id_, dropped), expected in want.items():
            by[id_].append((dropped, sorted(expected)))
    for i in ink.casia2013(part, parts):
        for dropped, expected in (by.get(i.id, ()) if name == "samples" else [(None, [])]):
            yield i.char, i.id, dropped, i.strokes if dropped is None else i.strokes[:dropped] + i.strokes[dropped + 1:], expected
