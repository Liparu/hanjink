# From the downloads to the ONNX files

**Work in progress.** The published `zh` model came from an earlier version of this code. The network for all three scripts is still being trained with this one; its results will be written here when they are measured.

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

# 5. all three scripts on one trunk
python train.py zh,zh-tw,ja --out runs/all                          # the same command continues an interrupted run
# 6. one file per script, and the two thresholds of the judge from the tuning writers
for s in zh zh-tw ja; do python export.py runs/all/state.pt $s --out models; done
python measure.py models/zh.onnx data/pen10.npz data/pen11.npz data/pen12.npz --part 1 --most 25000 --out zh-tuning.npz
python thresholds.py models/zh.json zh-tuning.npz
```

The lists of characters (`data/zh.json`, `data/zh-tw.json`, `data/ja.json`) come with the project. `alike` are characters drawn the same way;
`foreign` are characters that a source writes in another national form (Chinese pen samples of 直 do not teach the Japanese judge).

## Which drawings may be used for what

- `part` 0 teaches, 1 tunes (thresholds, choices), 2 is the test. `*-test.npz`, Omniglot and Tegaki never teach.
- The traditional pictures do not say who wrote them. They are divided by the number in the file name, so one person may be on both sides, and results on them are optimistic. About half of the characters of `zh-tw` rest on these pictures alone.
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
