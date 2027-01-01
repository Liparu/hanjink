# From the downloads to the ONNX files

Python 3.11 or newer with `numpy numba torch onnx onnxscript onnxruntime pillow`. One card with 5 GB of free memory is enough, and 4 GB of main memory.
Every step below runs from this folder.

```bash
bash prepare/download.sh raw                          # about 2.5 GB
K="--kanjivg raw/kanjivg.xml.gz"; H="--hanzi raw/graphics.txt"

# 1. handwriting with pen strokes (CASIA OLHWDB); the last writers of every training set are kept for tuning
python prepare/pen.py data/pen10.npz --tune 16 raw/Pot1.0Train.zip
python prepare/pen.py data/pen11.npz --tune 20 raw/Pot1.1Train.zip
python prepare/pen.py data/pen12.npz --tune 16 raw/Pot1.2Train.zip
python prepare/pen.py data/pen10b.npz raw/Pot1.0Test.zip            # the test writers of 1.0 teach too; the test is on 1.1 and 1.2
for v in 1 2; do python prepare/pen.py data/pen1$v-test.npz --part 2 raw/Pot1.${v}Test.zip; done
# another device and other people (HIT-OR3C): single characters teach, running text only measures
unrar x raw/character.rar raw/ && unrar x raw/document.rar raw/
python prepare/or3c.py raw/character data/tablet.npz data/tablet-test.npz
python prepare/or3c.py raw/document data/text.npz data/text-test.npz
# 2. traditional handwriting, traced from pictures
python prepare/images.py data/image-tw.npz data/image-tw-test.npz raw/all_data.zip.0*
# 3. printed models, fonts, and characters put together from parts of handwriting
python prepare/templates.py data $K $H
python prepare/fonts.py data raw/fonts/*.ttf
for s in zh zh-tw ja; do python prepare/compose.py $s data $K $H; done
python prepare/kana.py data $K
# 4. real Japanese strokes, only for measuring
python prepare/tests.py data --omniglot raw/strokes_background.zip --tegaki raw/tegaki-master.zip

# 5. all three scripts on one trunk, 100,000 steps
python train.py zh,zh-tw,ja --out runs/all                          # the same command continues an interrupted run
# 6. teach the traditional characters once more that the long run lost (see below)
python refit.py runs/all/state.pt zh-tw --work runs/refit-zh-tw --out runs/all/refit.pt
# 7. one file per script; the penalty for rare characters and the thresholds of the judge come from the tuning writers
for s in zh zh-tw ja; do python export.py runs/all/refit.pt $s --out models --rare .5; done
python measure.py models/zh.onnx data/pen10.npz data/pen11.npz data/pen12.npz data/tablet.npz data/text.npz --part 1 --most 15000 --out zh-tuning.npz
python measure.py models/zh-tw.onnx data/pen10.npz data/pen11.npz data/pen12.npz data/tablet.npz data/image-tw.npz --part 1 --most 15000 --out zh-tw-tuning.npz
python measure.py models/ja.onnx data/pen10.npz data/pen11.npz data/pen12.npz data/tablet.npz data/image-tw.npz data/composed-ja.npz data/omniglot-kana.npz --part 1 --most 15000 --out ja-tuning.npz
for s in zh zh-tw ja; do python thresholds.py models/$s.json $s-tuning.npz; done
```

The published thresholds rest on 15,000 drawings of every tuning set, on all 39,037 of the traditional pictures, and on the tuning drawings of the composed characters.

The lists of characters (`data/zh.json`, `data/zh-tw.json`, `data/ja.json`) come with the project. `foreign` are characters that a source writes in another national form (Chinese pen samples of 直 do not teach the Japanese judge).
`alike` are characters drawn the same way, the more common one first; `export.py` puts them into the menu in this order, because the drawing cannot tell which of them is meant:

- `zh-tw`: by the weights in [rime-essay](https://github.com/rime/rime-essay) (LGPL-3.0; for every character the sum over all entries with it), for example 棟 20,137 and 楝 1,051, 痲 136 and 痳 2, 日 1,091,529 and 曰 11,772, 胄 2,775 and 冑 1,923, 喦 403 and 嵒 43.
- `zh`: by the Mandarin sentences of [Tatoeba](https://tatoeba.org/en/downloads) (CC BY 2.0 FR, export of 30 December 2026, 89,567 sentences): 日 1,517 and 曰 5.
- `ja`: kana, kanji and the two kana scripts by the Japanese sentences of Tatoeba (249,030): ロ 3,249 and 口 1,536, ニ 2,652 and 二 1,777, カ 4,682 and 力 2,345, エ 1,640 and 工 369, タ 4,634 and 夕 722, ハ 1,121 and 八 200, ー 30,924 and 一 9,860, ト 26,664 and 卜 0, へ 3,890 and ヘ 336, べ 7,280 and ベ 1,456, ペ 1,337 and ぺ 101. A large kana always stands before its small form, whatever the count, because a small kana never stands alone and the size of a single drawing says nothing. り and リ (`told_apart`) keep the order that the network gives them: it was right for 18 of 24 tuning drawings.

## Who taught it

848 writers of OLHWDB1.0 to 1.2 (320 + 84 + 220 + 224; 3.1 million characters) and 100 writers of HIT-OR3C (676,300 characters) teach. 52 other writers of OLHWDB, 11 of the tablet and 10 of its running text tune. 120 writers of OLHWDB (60 of 1.1, 60 of 1.2), 11 of the tablet and 10 of the running text only test. The traditional pictures do not say who wrote them.

## How the published network was really trained

It was trained in two parts, and between them one rule of the picture changed.

- **Steps 0 to 70,000** used an earlier rule for the direction channels. Every stroke already counted as drawn to the right and down, but where two lines were equally close to a pixel, as in every bend, the line drawn first gave the direction. That left a faint trace (about 3 % of the inked pixels) of the order and the way the strokes were made, and the network learned to rely on it: with half of the strokes drawn backwards the first place on tuning writers of OLHWDB1.0 fell by 1.5 points after 10,000 steps, by 7.5 after 40,000 and by 10 after 70,000.
- **Steps 70,000 to 100,000** used the rule that `model.py` has now: such directions are averaged, a closed stroke has none, and the end of a stroke no longer counts in the frame. Reversed or reordered strokes give the same picture to the last pixel. The first place on tuning writers did not suffer from it (6,000 drawings each at 70,000 with the earlier rule, 20,000 each at the end: OLHWDB1.0 90.9 and 91.7 %, 1.1 97.4 and 97.4 %, 1.2 97.5 and 97.5 %).

To repeat exactly that way, use the patch that brings the earlier rule back for the first part:

```bash
patch -p1 < direction-before-70000.patch
python train.py zh,zh-tw,ja --out runs/all --stop 70000
patch -R -p1 < direction-before-70000.patch
python train.py zh,zh-tw,ja --out runs/all --begin 70000
```

A run that uses the present rule from the first step is the simpler way and what the command above does; it has not been tried, so its result is not known.
The random numbers start anew from the step number whenever a run continues, so an interrupted run does not see the same drawings as an unbroken one.
The first part was broken off at step 74,000; the last saved state, step 70,000, is where the second part began.

### Characters that the long run lost

After the last step the network never put 184 of the 13,074 traditional characters first on any tuning drawing, 棟, 納 and 擾 among them. All of them belong
to the 8,434 characters that fewer than fifty drawings teach, traced from pictures; 104 of those were not first even on a single one of
the drawings that had taught them. They were not missing from the start: on the same drawings the network was right in 84 % at step 70,000, in 56 % at
95,000 and in 23 % at 100,000, and storing the weights in 8 bits took the rest. The trunk still tells them apart, only their rows in
the last layer had drifted away, probably because a character is pushed away from the drawings of the others in every step, but
pulled to its own only once in some two hundred steps, and the optimizer forgets within fifty.
`refit.py` leaves the trunk and all other characters as they are and teaches again the rows of the characters that are first on
fewer than nine tenths of their own training drawings (713). The weight of their drawings was chosen on the tuning writers.
Of the 184, 18 were left (27 of 233 with the penalty for rare characters that the published file has). Four of these (棟, 痲, 喦, 墫) are drawn the same way as another character (楝, 痳, 嵒, 壿), so no drawing can tell which one is meant; the other 14 are rare: 潠垵岊愩榖櫙玵甂祅紎綝繟腏蹎.
The simplified and the Japanese characters were checked in the same way: none of them is lost. With the penalty one, 沨, is never first on its four tuning drawings; it is taken for 讽.

## Which drawings may be used for what

- `part` 0 teaches, 1 tunes (thresholds, choices), 2 is the test. `*-test.npz`, Omniglot and Tegaki never teach.
- The traditional pictures do not say who wrote them. They are divided by the number in the file name, so one person may be on both sides, and results on them are optimistic. 9,047 of the 13,074 characters of `zh-tw` rest on these pictures alone.
- A missing stroke is made by taking one away from a complete drawing; nobody wrote these mistakes.

## Sources and their terms

| source | used for | terms stated by the source |
|---|---|---|
| CASIA OLHWDB1.0-1.2 | all scripts | research only, no application form since 2020; commercial use is charged; copyright Institute of Automation, CAS |
| HIT-OR3C, online part (Harbin Institute of Technology, Shenzhen; TC11) | all scripts | published for research on the TC11 site, no form; the page states no licence |
| Traditional Chinese handwriting (chenkenanalytic/handwritting_data_all) | shared trunk, `zh-tw`, `ja` | CC BY-NC-SA 4.0 |
| KanjiVG | `ja`, templates | CC BY-SA 3.0 |
| Make Me a Hanzi | templates | Arphic Public License |
| Google Fonts (12 handwriting fonts) | `ja` | SIL OFL 1.1 |
| Omniglot | test and tuning of kana | MIT |
| Tegaki, Tomoe | test of kanji | GPL-2.0 (COPYING of tegaki-lab) |
