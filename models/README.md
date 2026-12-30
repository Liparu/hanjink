# Models

One pair of files per script: `zh` (simplified Chinese, 7,220 characters), `zh-tw` (traditional Chinese, 13,074) and `ja` (Japanese, 3,414: 177 kana and 3,237 kanji). `index.json` lists the scripts for the demo.

## `<script>.onnx`

Draws the strokes itself, so a library only passes points: no scaling, no picture, no resampling. Opset 20, ONNX Runtime, no custom operators.

- The frame ignores long tails: it reaches two standard deviations of the ink from its centre, what sticks out is pressed into the margin.
- Beside the ink the network sees the direction of the nearest line. Every stroke counts as drawn to the right and down, and in a bend the directions of the lines that meet there are averaged, so neither the order of the strokes nor the way they were drawn changes the answer. It does matter which points form one stroke: `stroke` has to change where the pen was lifted.

| input | type | meaning |
|---|---|---|
| `points` | float32 (n, s, 2) | x to the right, y down; any unit, any place |
| `stroke` | int64 (n, s) | number of the stroke each point belongs to (0, 1, 2 …); -1 fills up a shorter drawing at its end |
| `expected` | int64 (n) | index of the expected character in `chars`; 0 when only `scores` matters |

| output | type | meaning |
|---|---|---|
| `scores` | float32 (n, chars) | log-probability of every character of the script; rare characters are held back by `rare_penalty` |
| `other` | int64 (n) | most probable character that is not drawn the same way as the expected one |
| `margin` | float32 (n) | log-odds of the expected character against `other`, before rare characters are held back |
| `complete` | float32 (n) | how surely the drawing is the whole, correct expected character |

A stroke needs at least one point; a drawing needs at least one stroke. Pass one drawing at a time or a few: memory grows with n x s.

## `<script>.json`

- `format`: 1. `script`: its name.
- `chars`: list of characters in the order of `scores`.
- `alike`: groups of characters that are drawn the same way (日曰, 棟楝, ロ口), the more common one first. The network already treats them as one in `other` and `margin`. A drawing cannot tell which of them is meant, so in `scores` the best score of a group goes to its first character, the next best to the second and so on: a menu shows all of them, the common one on top. Only りリ keep their own scores, because the network can tell them apart. Nothing is left for a library to do.
- `learned_from`: for every character the best source it was taught from: `pen`, `image` (traced from pictures of handwriting), `composed` (put together from parts of handwriting), `font` (handwriting fonts), `model` (printed stroke models only), `foreign` (only drawings in another national form, so `complete` was never taught for it).
- `rare`, `rare_penalty`: characters outside the everyday set (`zh`: GB2312 level 1; `zh-tw`: Big5 level 1 and classical poems; `ja`: jōyō kanji and kana) and how much was taken off their `scores`. Add it back where rare characters are as likely as the others (inside a group of `alike` it no longer belongs to one character, so leave those alone).
- `thresholds`: for `1%`, `2%`, `5%` of right drawings questioned: `margin`, `complete`, `strict`.

## Rules

- **recognize:** the characters with the highest `scores`; probability = exp(score). To choose from a part of the script (only kana), leave the others out and scale again.
- **check:**
  1. `margin` below the threshold: "looks like `other`". Where `strict[expected]` contains `other`, the threshold is 0.
  2. otherwise `complete` below its threshold: "something is missing".
  3. otherwise it is right.
- An expected character that is not in `chars` gives no answer, neither right nor wrong.

Both libraries first leave out points that lie closer than 0.2 pixel of the 64 pixel picture to the last kept one; it saves time and memory and changes nothing visible.

## What the models learned from, and its terms

All three share one trunk, so every source below reached every file.

| source | used for | its terms |
|---|---|---|
| [CASIA OLHWDB 1.0–1.2](https://nlpr.ia.ac.cn/databases/handwriting/Home.html): 3.1 million characters by 848 writers, 84 of them the test writers of OLHWDB 1.0 | strokes of real handwriting | for research; commercial use by agreement with the Institute of Automation, CAS |
| [HIT-OR3C](http://www.iapr-tc11.org/mediawiki/index.php/Harbin_Institute_of_Technology_Opening_Recognition_Corpus_for_Chinese_Characters_%28HIT-OR3C%29), online part: 676,300 characters by 100 writers on a tablet | strokes of real handwriting | published for research; the page states no licence |
| [Handwritten traditional characters](https://github.com/chenkenanalytic/handwritting_data_all): 465,659 pictures turned into strokes | rare and traditional forms | CC BY-NC-SA 4.0 |
| [KanjiVG](https://kanjivg.tagaini.net) | stroke templates, kana, parts of Japanese characters | CC BY-SA 3.0 |
| [Make Me a Hanzi](https://github.com/skishore/makemeahanzi) | stroke templates | Arphic Public License |
| 12 handwriting fonts from [Google Fonts](https://fonts.google.com) | Japanese forms | SIL Open Font License 1.1 |

Drawings of 52 more CASIA writers and 11 more writers of the tablet did not teach; the penalty and the thresholds were chosen on them, on running text by 10 people from the tablet and on pictures that did not teach. The drawings of the ICDAR 2013 competition set, on which [benchmark/](../benchmark/README.md) measures, are not among the CASIA drawings used here, and its writers are other people. Neither the tablet nor the pictures say who the writers were, so for these two that cannot be shown.

The models are for non-commercial use, under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## What stands behind the characters

| script | strokes of a pen | pictures of handwriting | put together from parts of handwriting | handwriting fonts and models | only another national form |
|---|---|---|---|---|---|
| `zh` | 7,185 | 26 | 7 | 0 | 2 |
| `zh-tw` | 4,018 | 9,047 | 9 | 0 | 0 |
| `ja` | 1,788 | 973 | 500 | 153 | 0 |

- A character that only pictures teach was drawn by people, but its strokes were traced by a program. The pictures do not say who drew them.
- In `zh` 㧑 䝙 䯄 嚱 袴 飏 飖 were put together from parts of handwriting, and 矰 and 遝 were seen only in another national form. In `zh-tw` 嚱 峯 爲 牀 竈 羣 衆 袴 裏 were put together. Which characters of `ja` have no handwriting of their own behind them, `learned_from` says.
- Fourteen rare traditional characters (潠 垵 岊 愩 榖 櫙 玵 甂 祅 紎 綝 繟 腏 蹎) never came first on a drawing kept for tuning.
- A missing stroke was taught by taking one away from a complete drawing; nobody wrote these mistakes.
- Finger and mouse were not measured.
