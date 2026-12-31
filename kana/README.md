# Kana in one Python file

`kana.py` reads one handwritten hiragana or katakana from its pen strokes. The network and its weights are in the file itself, 26.6 kB in all. It imports nothing, not even from the standard library, and runs on Python 3.9 or newer.

```python
import kana

strokes = [[(10, 35), (55, 33), (92, 31)], [(52, 6), (51, 40), (43, 66), (20, 94)]]
kana.read(strokes)                         # [('ナ', 0.85), ('オ', 0.01), ...]
kana.read(strokes, only=kana.HIRAGANA)     # [('う', 0.08), ('す', 0.07), ...]
```

A stroke is a list of points `(x, y)`; y grows downwards, the unit and the place do not matter. The order and the direction of the strokes play no part. Copy the file into your project, or feed it from the command line, one drawing a line:

```sh
echo '[[[10, 30], [90, 25]], [[50, 5], [45, 95]]]' | python kana.py
```

## How often it is right

Measured on Omniglot, single kana by 17 people whose writing the network never saw, drawn stroke by stroke on a web page. Beside it stands the large network it learned from (17 MB, needs ONNX Runtime): an earlier state of [`ja`](../models/README.md), which is not published and reads kana a little differently from the one in `models/`.

| | drawings | first | in the first 3 | first, ヘ and へ, リ and り as one | first, only this kana |
| --- | ---: | ---: | ---: | ---: | ---: |
| hiragana, this file | 782 | 94.8 % | 99.5 % | 96.7 % | 97.7 % |
| hiragana, large network | 782 | 94.5 % | 99.9 % | 98.0 % | 99.5 % |
| katakana, this file | 765 | 88.9 % | 97.9 % | 90.6 % | 91.5 % |
| katakana, large network | 765 | 89.4 % | 98.0 % | 91.1 % | 92.4 % |

*ヘ and へ, リ and り as one*: they are written alike and a single drawing cannot say which it is. *Only this kana*: the reader was told whether to expect hiragana or katakana (`only=`). What it confuses most besides these pairs: ソ and ン, シ and ツ, コ and ユ, し and レ.

One drawing takes about 60 ms on one core of a Ryzen 9 9950X3D, in plain Python.

## What it does not do

- **Small kana.** っ differs from つ only in size and place, so the answer is always the large one. `kana.SMALL` turns it into the small one when your page knows that it was small.
- **Not measured on real handwriting:** が, ぱ and all others with ゛ or ゜, ー, and ケ: the test has none of them. The network knows them from fonts, from KanjiVG and from what the large network took for kana among handwritten characters.
- **The people of the test** drew single characters, and nothing says how many of them write Japanese every day.
- It always answers with a kana, even for a scribble. The probabilities tell how sure it is among kana, not whether the drawing is one.

## Teaching it again

```sh
python train.py --data ../training/data --teacher ../training/runs/all/state.pt --out runs
```

One command, about two hours on one graphics card; run again it goes on where it stopped. It needs `numpy numba torch`, the data of steps 1 to 4 in [`../training`](../training/README.md) and the large network, from which the small one learns. At the end it writes the weights into `kana.py`.

`python test.py` checks the file: no import, its size, the drawings in `samples.json`, any scale, order and direction of strokes. `python measure.py ../training/data/omniglot-kana.npz` makes the rows of this file in the table above.

## Licence

The code is MIT. The weights are not: they learned from sources with their own terms (the list is in [`../training`](../training/README.md)), one of which is CC BY-NC-SA 4.0, so take them as CC BY-NC-SA 4.0, for non-commercial use, like the other models here.
