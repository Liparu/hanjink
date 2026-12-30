"""One stroke format for everybody, and the converters into it.

Ink: {"id": "C001/3265", "char": "益", "writer": "C001", "strokes": [[[x, y], ...], ...]}, y grows downwards.

    python ink.py casia2013 > casia2013.jsonl      # any set as JSON lines, for an engine of your own
"""
import gzip
import json
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import namedtuple
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
Ink = namedtuple("Ink", "id char writer strokes")


def pot(raw):
    """CASIA .pot: [(character, strokes), ...]"""
    out, i = [], 0
    while i + 8 <= len(raw):
        size, = struct.unpack_from("<H", raw, i)
        if size < 8:
            break
        strokes = [[]]
        for x, y in struct.iter_unpack("<hh", raw[i + 8:i + 8 + (size - 8) // 4 * 4]):
            if (x, y) == (-1, 0):
                strokes.append([])
            elif (x, y) == (-1, -1):
                break
            else:
                strokes[-1].append((x, y))
        out.append((raw[i + 2:i + 6][1::-1].decode("gbk", "replace"), [s for s in strokes if s]))
        i += size
    return out


def casia2013(part=0, parts=1):
    """ICDAR 2013 competition set, online part: 60 writers, 3,755 characters each"""
    with zipfile.ZipFile(DATA / "casia2013" / "competition_POT.zip") as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".pot"))[part::parts]:
            writer = Path(name).stem[:4]
            for i, (char, strokes) in enumerate(pot(z.read(name))):
                yield Ink(f"{writer}/{i}", char, writer, strokes)


def traditional():
    """The fixed sample of samples/traditional.tsv: pen, from the test writers of OLHWDB 1.1 and 1.2; and strokes traced by a program
    from pictures of handwriting (github.com/chenkenanalytic/handwritting_data_all, CC BY-NC-SA 4.0), which lie in samples/."""
    rows = [r.split("\t") for r in (DATA.parent / "samples" / "traditional.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    pen, files = {i: c for s, i, c in rows if s == "pen"}, {}
    for i in pen:
        files.setdefault(i.rsplit("/", 1)[0], []).append(int(i.rsplit("/", 1)[1]))
    for name, places in files.items():
        version, writer = name.split("/")
        with zipfile.ZipFile(DATA / "casia-test" / f"Pot{version}Test.zip") as z:
            every = pot(z.read(next(n for n in z.namelist() if Path(n).name == f"{writer}.pot")))
        for k in places:
            yield Ink(f"{name}/{k}", pen[f"{name}/{k}"], writer, every[k][1])
    with gzip.open(DATA.parent / "samples" / "traditional-pictures.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            yield Ink(d["id"], d["char"], None, d["strokes"])


def _tegaki(root):
    return [[(float(p.get("x")), float(p.get("y"))) for p in s.iter("point")] for s in root.iter("stroke") if s.find("point") is not None]


def tegaki(who):
    """250 kanji by one native ('native') or one learner ('learner') of Japanese"""
    with zipfile.ZipFile(DATA / "tegaki" / "tegaki.zip") as z:
        for name in sorted(n for n in z.namelist() if f"/japanese-{who}1/" in n and n.endswith(".xml")):
            root = ET.fromstring(z.read(name))
            char = (root.findtext("utf8") or chr(int(Path(name).stem))).strip()
            yield Ink(f"{who}/{'/'.join(Path(name).parts[-4:])}", char, who, _tegaki(root))


HIRAGANA = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"


def omniglot():
    """Kana drawn on a computer: the 5 of Omniglot's 20 people that mini-kanji keeps for its test"""
    kana = {"hiragana": {k: c for k, c in zip([*range(1, 45), 47, 48], HIRAGANA)},
            "katakana": {k: chr(ord(c) + 96) for k, c in zip([*range(1, 44), 46, 47], HIRAGANA.replace("け", ""))}}
    with zipfile.ZipFile(DATA / "omniglot" / "strokes_background.zip") as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".txt") and ("(hiragana)" in n or "(katakana)" in n)):
            script = "hiragana" if "(hiragana)" in name else "katakana"
            number, writer = int(name.split("/character")[1][:2]), "omni" + name[-6:-4]
            if number not in kana[script] or int(name[-6:-4]) not in (4, 8, 12, 16, 20):
                continue
            strokes = [[]]
            for line in z.read(name).decode().splitlines():
                if line == "BREAK":
                    strokes.append([])
                elif line and line != "START":
                    x, y, *_ = line.split(",")
                    strokes[-1].append((float(x), -float(y)))
            yield Ink(f"{writer}/{script}{number}", kana[script][number], writer, [s for s in strokes if s])


SETS = {"casia2013": casia2013, "native": lambda: tegaki("native"), "learner": lambda: tegaki("learner"), "kana": omniglot, "traditional": traditional}

if __name__ == "__main__":
    for ink in SETS[sys.argv[1]]():
        print(json.dumps(ink._asdict(), ensure_ascii=False))
