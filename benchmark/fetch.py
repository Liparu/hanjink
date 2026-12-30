"""Downloads the test sets and the other engines into benchmark/data (about 500 MB). Nothing of it is part of this repository.

    python benchmark/fetch.py            # everything
    python benchmark/fetch.py opencc     # only what the tables need
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
HF = "https://huggingface.co/{}/resolve/main/{}"
# folder, file, address, SHA-256, terms
FILES = [
    ("opencc", "STCharacters.txt", "https://raw.githubusercontent.com/BYVoid/OpenCC/master/data/dictionary/STCharacters.txt", "12db6e837e7c68a3055360aa7cb49e80e23e0ea4704fdce78a7ccda3730b4016", "Apache-2.0"),
    ("opencc", "TWVariants.txt", "https://raw.githubusercontent.com/BYVoid/OpenCC/master/data/dictionary/TWVariants.txt", "245b94eb5842957e735dd44b7e7d4ff469a3643126cc8fa511adda5281e9cb86", "Apache-2.0"),
    ("opencc", "HKVariants.txt", "https://raw.githubusercontent.com/BYVoid/OpenCC/master/data/dictionary/HKVariants.txt", "a69944bed6711f25d403a81cc051ddb98ae2605ad04976a11bd2010f1b8d2287", "Apache-2.0"),
    ("casia2013", "competition_POT.zip", "https://nlpr.ia.ac.cn/databases/Download/competition/competition_POT.zip", "c84e1479179fed168e7eca943b81faa24885d5acb5a12997651ad7e8a1d1e564", "CASIA, for research: https://nlpr.ia.ac.cn/databases/handwriting/Home.html"),
    ("casia-test", "Pot1.1Test.zip", "https://nlpr.ia.ac.cn/databases/Download/Online/CharData/Pot1.1Test.zip", "3cb08e36dc862b7f811fe16c4bb9bcf2e211b826484071ae14e6eb67ecf59103", "CASIA, for research: https://nlpr.ia.ac.cn/databases/handwriting/Home.html"),
    ("casia-test", "Pot1.2Test.zip", "https://nlpr.ia.ac.cn/databases/Download/Online/CharData/Pot1.2Test.zip", "55bf8ebfceda163c27be52061d576693aa8f687fde028b11bc24c1001632d6f7", "CASIA, for research: https://nlpr.ia.ac.cn/databases/handwriting/Home.html"),
    ("omniglot", "strokes_background.zip", "https://raw.githubusercontent.com/brendenlake/omniglot/master/python/strokes_background.zip", "c1e445d158fd74b6adf81f1387ebe051f5a23923bdb0c16f539d6e707ce056d4", "MIT"),
    ("tegaki", "tegaki.zip", "https://github.com/tegaki/tegaki/archive/7a74e442c4130cccc226a7e7c2b683ac94c0cccb.zip", None, "GPL-2.0"),
    ("ppocr", "inference.onnx", HF.format("PaddlePaddle/PP-OCRv6_medium_rec_onnx", "inference.onnx"), "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba", "Apache-2.0"),
    ("ppocr", "inference.yml", HF.format("PaddlePaddle/PP-OCRv6_medium_rec_onnx", "inference.yml"), "991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129", "Apache-2.0"),
    ("lt8", "model.fp16.onnx", HF.format("LT8/japanese-handwriting-onnx", "model.fp16.onnx"), "5db35edaf98b482e3e1c6e62edc6d78daf0e7d72720509ddff4aee08b707ce1d", "ETL Character Database terms"),
    ("lt8", "labels.json", HF.format("LT8/japanese-handwriting-onnx", "labels.json"), "aa1aad5748608ab129181118aaedefacfed8b5d09174f3f15cf6a92ad4281233", "ETL Character Database terms"),
]
# name, repository, commit, terms
CODE = [
    ("HanziLookupJS", "gugray/HanziLookupJS", "b21124f771ddd91f131e62aa478bc188f6ec78d3", "GPL-3.0; data: Arphic Public License, GPL"),
    ("cnn_chinese_hw", "mcyph/cnn_chinese_hw", "d4ac111f42ea294ba95954e8e0409ad161cee4f9", "LGPL-2.1"),
    ("mini-kanji", "ynishi2014/mini-kanji", "9314b507faf28c7911ba36431bd437ea0f7a521b", "MIT; weights CC BY-SA 4.0"),
]


def get(address, to, digest=None):
    """to a .part file first, so that an interrupted download is not taken for a whole one"""
    to.parent.mkdir(parents=True, exist_ok=True)
    part, sha = to.with_name(to.name + ".part"), hashlib.sha256()
    request = urllib.request.Request(address, headers={"User-Agent": "benchmark-fetch/1.0"})
    with urllib.request.urlopen(request, timeout=120) as r, part.open("wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
            sha.update(block)
    if digest and sha.hexdigest() != digest:
        sys.exit(f"{address} is not the file this benchmark was made with")
    part.rename(to)


def main():
    only = set(sys.argv[1:])
    for folder, file, address, digest, terms in FILES:
        to = DATA / folder / file
        if (only and folder not in only) or to.exists():
            continue
        print(f"{folder}/{file} ({terms})", flush=True)
        get(address, to, digest)
    for name, repository, commit, terms in CODE:
        to = DATA / "repos" / name
        if (only and name not in only) or to.exists():
            continue
        print(f"{name} ({terms})", flush=True)
        packed = to.with_name(name + ".zip")
        get(f"https://github.com/{repository}/archive/{commit}.zip", packed)
        with zipfile.ZipFile(packed) as z:
            z.extractall(DATA / "repos")
        packed.unlink()
        (DATA / "repos" / f"{name}-{commit}").rename(to)


if __name__ == "__main__":
    main()
