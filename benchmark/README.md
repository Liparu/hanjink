# Benchmark: single handwritten characters from pen strokes

One command makes all tables of [RESULTS.md](RESULTS.md):

```sh
pip install numpy
python benchmark/fetch.py opencc      # lists of variant characters, 50 kB
python benchmark/run.py
```

This recounts the tables from the stored answers of all engines (`answers/`). To let the engines answer again:

```sh
pip install onnxruntime pillow pyyaml torch      # torch only for cnn_chinese_hw; Node 20 or newer for the engines in JavaScript
npm install
python benchmark/fetch.py                        # test sets and engines, about 500 MB
python benchmark/run.py --fresh                  # or --fresh ppocr hanzilookup-mmah ...
```

Google ML Kit runs only on a phone or in the emulator: [mlkit/](mlkit/).

## What is measured

- **Recognizing.** The whole ICDAR 2013 competition set (CASIA): 224,590 drawings of 3,755 characters by 60 writers; and a sample of it, 60 drawings of each writer, drawn at random once and then fixed in `samples/recognize.tsv`. In what share is the right character first, among the first five, among the first ten?
- **Checking.** A drawing and the character it should be (`samples/check.tsv`): right drawings, drawings of a look-alike (未 written where 末 should be), and right drawings with one random stroke taken away. How many wrong ones are noticed, and how many right ones are questioned for it?
- **Traditional characters.** A sample drawn at random once and then fixed in `samples/traditional.tsv`: 3,000 drawings with a pen, 25 by each of the 120 test writers of OLHWDB 1.1 and 1.2, of characters that traditional and simplified script write the same way; and 3,000 [pictures of handwriting](https://github.com/chenkenanalytic/handwritting_data_all) that were kept for the test, turned into strokes by a program; these strokes lie in `samples/` under the terms of their source, CC BY-NC-SA 4.0.
- **Japanese.** 250 kanji by one native writer and 250 by one learner (Tegaki), and the basic kana of five people (Omniglot), who had no part in the training or the tuning of hanjink; three others of the same collection were used for tuning.

## The same rules for everybody

- Every engine gets the same strokes, scaled only as its own instructions ask. What had to be chosen beyond them (the point spacing for HanziLookupJS) was chosen on other writers.
- Engines that read images get the strokes drawn as black lines on white.
- Any traditional form of a simplified character counts as right (OpenCC's list), for all engines. In Japanese, characters drawn the same way count as one (ロ and 口, and small and large kana, which cannot be told apart without a frame).
- Letters, digits and signs in the answers are left out, so that 二 does not lose to `=`, 丁 to `J` or く to `<`; in the Chinese tables kana and loose radicals (⺮) too.
- The engines know different numbers of characters. **The columns "of 3,755" are the ones to compare:** they leave out of each engine's answer everything that is not among the 3,755 characters of the test.
- Of answers with several characters (`竹本` for one drawing) only the single characters are kept.

## hanjink and Google ML Kit

With answers limited to the set's 3,755 characters, hanjink puts the right one first in 97.41 %, Google ML Kit in 97.09 %: 0.32 points more, 95% writer-bootstrap confidence interval 0.17 to 0.51. hanjink is ahead with 45 of the 60 writers, Google with 12. Among the first five there is no clear winner (99.68 and 99.66 %, interval of the difference -0.01 to +0.06). What stands behind these numbers:

- **This is the second network of ours measured on this set.** The first one had 97.06 %, not ahead of Google, and being ahead became the aim. After the second one was measured, 日 was put before 曰, which is drawn the same way; that was decided on other drawings, and the set was read once more (two more drawings right). Earlier results on the set also had a part in the design of the check and in the first list of look-alikes. The weights, the thresholds and the penalty below come from other drawings.
- **Our training drawings come from the same laboratory and the same kind of pen as the test, but from other people.** What Google's model learned from is not known.
- **How Google's ran:** ML Kit for Android, version 19.0.0, model downloaded on 29 December 2026, in an emulator. It got the strokes in the order they were written, but no times (the set has none), and no preceding text (there is none). [Google says](https://developers.google.com/ml-kit/vision/digital-ink-recognition/android) that the size of the writing area can improve accuracy, so everything was read both without it and with it, on 31 December 2026. **On this set the size made it a little worse:** 96.87 instead of 97.09 % first, 99.60 instead of 99.66 % among the first five. The numbers above are the better ones, without it; both stand in [RESULTS.md](RESULTS.md). The set does not say how large the writer's box was, so the area was a square as large as the drawing; the true box might help more.
- **Rare characters are held back in hanjink.** The model takes 0.5 off the score of the 3,465 characters it knows beyond the common 3,755. That is how it ships, and the size was chosen on other writers; but this test asks only for those 3,755, so in the columns "of all it knows" the penalty helps hanjink by about 0.1 point (estimated on the sample). In the columns "of 3,755" it plays no part.
- **Google gives at most ten suggestions,** although fifty were asked for. The columns "of 3,755" can only filter those ten, while hanjink chooses from all 3,755. That favours hanjink among the first five and ten; in the first place it can make at most 0.004 points.
- **Others have read this set as well or better.** The winner of the 2013 competition had 97.39 %, a single network of 23.5 MB in 2016 97.55 %, and 97.91 % when it adapted itself to each writer ([Zhang, Bengio, Liu 2016](https://arxiv.org/abs/1606.05763), table 3), all with the same 3,755 characters.

## Traditional and Japanese beside Google

- **Traditional, with a pen:** hanjink puts the right character first in 97.9 %, Google in 97.0 % (0.9 points more, interval over the 120 writers 0.3 to 1.5); among the first five there is no clear winner. These are only characters that both scripts write the same way. Google's settings for Taiwan and for Hong Kong gave the same first answer for every one of these drawings.
- **Traditional, from pictures: not a test of Google.** It puts the right character first in 8 % of the common ones, because a program made up the order and the direction of these strokes and Google's recognizer depends on both. We tried it on the 3,000 pen drawings: with the strokes in random order and about half of them turned round, Google fell from 97.0 to 6.5 %; hanjink, which looks at neither, stayed at 97.9 %. How much an ordinary mistake in the order costs was not measured.
- **Japanese:** kanji are read about equally well; of the kana of five people hanjink reads more (99.1 and 80.4 % of hiragana, 88.0 and 47.1 % of katakana). The size of the writing area did not help Google here either.

## What the numbers do not say

- The competition writers wrote with a pen on paper that recorded the strokes, quickly and often joining them; half of the drawings have at least five strokes fewer than the printed form. Engines that compare stroke by stroke in the written order (HanziLookupJS, cnn_chinese_hw) are made for careful writing and do far better there: HanziLookupJS found 60 % of the 250 careful kanji at once.
- Nobody measured a finger or a mouse.
- The missing strokes are artificial: taken away from complete drawings.
- **The writers of the traditional pictures are not named,** so the same people may have written what hanjink learned from. Its result on them is better than it should be. The strokes were traced by a program, so their order and direction are not those of the hand; hanjink ignores both, but a recognizer that uses them, such as Google's, cannot show there what it can do.
- The Japanese sets are small and careful: one native writer, one learner, and five people who copied kana. On more people (17 of Omniglot, 765 drawings of katakana, 782 of hiragana) LT8 reads katakana better than hanjink, 92.8 to 90.1 %, and hanjink reads hiragana better, 97.6 to 91.6 %.
- PP-OCRv6 is made for lines of text in photographs, not for single drawn characters.
- A single kana is hard to tell from a kanji or from the other kana without its neighbours (ロ 口, ソ ン). Google's recognizer is made for text and got no text around it, which may be why it falls behind in kana.
- The times are of one processor core on busy computers, not always the same one, and serve only for a rough comparison.

## Your own engine

Add a class to `engines/` (`Dense` when it scores every character, `Listed` when it returns a list) and a line to `run.py`. `python benchmark/ink.py casia2013` prints any set as JSON lines:

```json
{"id": "C001/3265", "char": "益", "writer": "C001", "strokes": [[[6125, 1725], [6124, 1729]], [[6144, 1775]]]}
```
