# Benchmark: single handwritten characters from pen strokes

One command makes all tables of [RESULTS.md](RESULTS.md):

```sh
pip install numpy
python benchmark/fetch.py opencc      # a list of variant characters, 36 kB
python benchmark/run.py
```

This recounts the tables from the stored answers of all engines (`answers/`). To let the engines answer again:

```sh
pip install onnxruntime pillow pyyaml torch      # torch only for cnn_chinese_hw; Node 20 or newer for the engines in JavaScript
npm install
python benchmark/fetch.py                        # test sets and engines, about 400 MB
python benchmark/run.py --fresh                  # or --fresh ppocr hanzilookup-mmah ...
```

Google ML Kit runs only on a phone or in the emulator: [mlkit/](mlkit/).

## What is measured

- **Recognizing.** 60 drawings of each of the 60 writers of the ICDAR 2013 competition set (CASIA), 3,600 in all, drawn at random once and then fixed in `samples/recognize.tsv`; and the whole set. In what share is the right character first, among the first five, among the first ten?
- **Checking.** A drawing and the character it should be (`samples/check.tsv`): right drawings, drawings of a look-alike (未 written where 末 should be), and right drawings with one random stroke taken away. How many wrong ones are noticed, and how many right ones are questioned for it?
- **Japanese.** 250 kanji by one native writer and 250 by one learner (Tegaki), and the basic kana of five people (Omniglot).

## The same rules for everybody

- Every engine gets the same strokes, scaled only as its own instructions ask. What had to be chosen beyond them (the point spacing for HanziLookupJS) was chosen on other writers. Nothing was chosen on the test set, for this project's own model either.
- Engines that read images get the strokes drawn as black lines on white.
- Any traditional form of a simplified character counts as right (OpenCC's list), for all engines. In Japanese, characters drawn the same way count as one (ロ and 口, and small and large kana, which cannot be told apart without a frame). Letters, digits and signs in the answers are left out there, so that く does not lose to `<`.
- The engines know different numbers of characters. The columns "of 3,755" leave out of each engine's answer everything that is not among the 3,755 characters of the test.
- Of answers with several characters (`竹本` for one drawing) only the single characters are kept.

## What the numbers do not say

- The competition writers wrote with a pen on paper that recorded the strokes, quickly and often joining them; half of the drawings have at least five strokes fewer than the printed form. Engines that compare stroke by stroke in the written order (HanziLookupJS, cnn_chinese_hw) are made for careful writing and do far better there: HanziLookupJS found 60 % of the 250 careful kanji at once.
- Nobody measured a finger or a mouse.
- The missing strokes are artificial: taken away from complete drawings.
- The Japanese sets are small and careful.
- PP-OCRv6 is made for lines of text in photographs, not for single drawn characters.
- The times are of one processor core on a busy server and serve only for a rough comparison.

## Your own engine

Add a class to `engines/` (`Dense` when it scores every character, `Listed` when it returns a list) and a line to `run.py`. `python benchmark/ink.py casia2013` prints any set as JSON lines:

```json
{"id": "C001/3265", "char": "益", "writer": "C001", "strokes": [[[6125, 1725], [6124, 1729]], [[6144, 1775]]]}
```
