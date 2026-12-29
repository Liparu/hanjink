# Models

One pair of files per script. Now here: `zh` (simplified Chinese, 7,220 characters). In training: `zh-tw` (traditional Chinese) and `ja` (Japanese). `index.json` lists the scripts for the demo.

## `<script>.onnx`

Draws the strokes itself, so a library only passes points. Opset 20, ONNX Runtime, no custom operators.

| input | type | meaning |
|---|---|---|
| `points` | float32 (n, s, 2) | x to the right, y down; any unit, any place |
| `stroke` | int64 (n, s) | number of the stroke each point belongs to (0, 1, 2 …); -1 fills up a shorter drawing at its end |
| `expected` | int64 (n) | index of the expected character in `chars`; 0 when only `scores` matters |

| output | type | meaning |
|---|---|---|
| `scores` | float32 (n, chars) | log-probability of every character of the script |
| `other` | int64 (n) | most probable character that is not drawn the same way as the expected one |
| `margin` | float32 (n) | `scores[expected] - scores[other]` |
| `complete` | float32 (n) | how surely the drawing is the whole, correct expected character |

A stroke needs at least one point; a drawing needs at least one stroke. Pass one drawing at a time or a few: memory grows with n x s.

## `<script>.json`

- `format`: 1. `script`: its name.
- `chars`: list of characters in the order of `scores`.
- `alike`: groups of characters that are drawn the same way (日曰, ロ口). The network already treats them as one in `other` and `margin`; a menu shows both.
- `learned_from`: for every character the best source it was taught from: `pen`, `image` (traced from pictures of handwriting), `composed` (put together from parts of handwriting), `font` (handwriting fonts), `model` (printed stroke models only).
- `thresholds`: for `1%`, `2%`, `5%` of right drawings questioned: `margin`, `complete`, `strict`.

## Rules

- **recognize:** the characters with the highest `scores`; probability = exp(score). To choose from a part of the script (only kana), leave the others out and scale again.
- **check:**
  1. `margin` below the threshold: "looks like `other`". Where `strict[expected]` contains `other`, the threshold is 0.
  2. otherwise `complete` below its threshold: "something is missing".
  3. otherwise it is right.
- An expected character that is not in `chars` gives no answer, neither right nor wrong.

Both libraries first leave out points that lie closer than 0.2 pixel of the 64 pixel picture to the last kept one; it saves time and memory and changes nothing visible.

## What the model learned from, and its terms

| source | used for | its terms |
|---|---|---|
| [CASIA OLHWDB 1.0–1.2](https://nlpr.ia.ac.cn/databases/handwriting/Home.html), training parts: 2.8 million characters by 764 writers | strokes of real handwriting | for research; commercial use by agreement with the Institute of Automation, CAS |
| [Handwritten traditional characters](https://github.com/chenkenanalytic/handwritting_data_all): 160,000 pictures turned into strokes | rare and traditional forms | CC BY-NC-SA 4.0 |
| [Make Me a Hanzi](https://github.com/skishore/makemeahanzi) | stroke templates | Arphic Public License |
| [KanjiVG](https://kanjivg.tagaini.net) | stroke templates | CC BY-SA 3.0 |

The models are for non-commercial use, under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Of the 7,220 characters, 飏 袴 飖 䯄 嚱 䝙 㧑 have no handwritten sample behind them; they were put together from parts of real handwriting.
