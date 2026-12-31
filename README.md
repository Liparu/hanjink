# hanjink

[中文](README.zh.md) · [日本語](README.ja.md)

**Handwriting recognition for Chinese and Japanese that also knows when a character is written wrong.** Everything happens on the device, in the browser, Node, Python or Rust: no server, no account, nothing you write is sent anywhere.

![A handwritten 千 with the list of what it may be, checked against 干](docs/demo.png)

- **More accurate than Google ML Kit** on 224,590 quickly written drawings of everyday simplified characters: the right one comes first in 97.4 %, with Google's recognizer in 97.1 %. The lead is small but steady: hanjink was ahead with 45 of the 60 writers, Google with 12. [How it was measured](#how-well-it-reads)
- **It sees the mistake, not just the character.** Tell it what should be there and it says that this *looks like 千*, or that *something is missing*. At its strictest setting (`strictness: 5`) it notices 96 % of look-alikes and 90 % of missing strokes, and questions 4 % of right characters. Going by Google's first guess alone, almost two thirds of the characters with a missing stroke would be taken for right.
- **Write it your way.** In any order, in any direction, strokes joined or apart. We shuffled the strokes of 3,000 pen drawings and turned about half of them round: Google fell from 97.0 to 6.5 %, hanjink [stayed at 97.9 %](benchmark/README.md#traditional-and-japanese-beside-google).
- **Rare characters too:** more than 7,000 simplified, 13,000 traditional and 3,200 Japanese ones, and kana.
- **A few lines to add.** A small library and one model of 17 to 23 MB for each script, on top of ONNX Runtime (in a web page another 15 MB, 4 MB compressed; the Rust one needs no runtime).
- **Or no library at all:** [hanjink mini](mini/README.md) is a whole recognizer of simplified characters in one 0.9 MB web page, and [kana.py](kana/README.md) reads kana from a single 27 kB Python file. Both suggest characters but do not check them, and read less surely than the full models.

It is made for apps that teach writing, dictionaries and input by hand. To teach stroke order, use [Hanzi Writer](https://hanziwriter.org), which checks stroke by stroke.

| script | knows | model |
|---|---|---|
| `zh` simplified Chinese | 7,220 characters | 19 MB |
| `zh-tw` traditional Chinese | 13,074 characters | 23 MB |
| `ja` Japanese | 3,237 kanji and 177 kana | 17 MB |

The examples below use `zh`; put `zh-tw` or `ja` in its place for the others. What they cannot do is under [Traditional and Japanese](#traditional-and-japanese).

The name is hanzi + kanji + ink.

## In a web page

Copy `js/`, `models/`, `demo/ort/` (ONNX Runtime Web) and `demo/pad.js` to your site. The page must come from a web server, not from a file.

```html
<!doctype html>
<meta charset="utf-8">
<canvas id="pad" style="width: 300px; height: 300px; touch-action: none; border: 1px solid"></canvas>
<button id="clear" style="touch-action: manipulation">Clear</button>
<p id="found"></p>
<p id="verdict"></p>
<script src="ort/ort.wasm.min.js"></script>
<script type="module">
  import { load } from './js/hanjink.js';
  import { Pad } from './pad.js';
  const zh = await load('zh', { models: './models/' });

  const pad = new Pad(document.getElementById('pad'), async () => {        // after every stroke
    const found = await zh.recognize(pad.strokes);                         // [{ char: '千', probability: 0.89 }, ...]
    const verdict = await zh.check(pad.strokes, '千');                      // { ok: true, reason: null, looksLike: null, ... }
    document.getElementById('found').textContent = found.map(f => f.char).join(' ');
    document.getElementById('verdict').textContent = JSON.stringify(verdict);
  });
  document.getElementById('clear').onclick = () => pad.clear();            // pad.undo() takes the last stroke back
</script>
```

This is a whole page: write 千 in the square. `demo/pad.js` collects the strokes from a finger, a pen or a mouse; you can also bring your own. `pad.strokes` is an array of strokes, each an array of points `[x, y]`, with y growing downwards; any size and position.

### With npm

`npm install --install-links path/to/this/folder` installs the models too, all three, and ONNX Runtime.

- **In Node:** `import { load } from 'hanjink-js'; const zh = await load('zh');`
- **With a bundler** such as Vite: copy `models/` to the folder that is served as it is (`public/models/`) and call `await load('zh', { models: '/models/' })`.

## In Python

```sh
pip install .
```

This installs the models too, all three.

```python
import hanjink

strokes = [[(82, 18), (60, 30), (34, 38)], [(18, 52), (50, 50), (88, 47)], [(52, 34), (52, 60), (51, 92)]]
hanjink.recognize(strokes, "zh")      # [('千', 0.89), ('干', 0.04), ...]
hanjink.check(strokes, "千", "zh")    # {'ok': True, 'reason': None, 'looks_like': None, ...}
```

## In Rust

```toml
[dependencies]
hanjink = { path = "path/to/this/folder/rust" }
```

```rust
fn main() -> Result<(), hanjink::Error> {
    let zh = hanjink::Recognizer::load("path/to/this/folder/models", "zh")?;
    let strokes = [
        vec![[82.0, 18.0], [60.0, 30.0], [34.0, 38.0]],
        vec![[18.0, 52.0], [50.0, 50.0], [88.0, 47.0]],
        vec![[52.0, 34.0], [52.0, 60.0], [51.0, 92.0]],
    ];
    println!("{:?}", zh.recognize(&strokes, 10, None)?);   // [('千', 0.89), ('干', 0.04), ...]
    println!("{:?}", zh.check(&strokes, '千', 2)?);         // Verdict { ok: Some(true), reason: None, ... }
    Ok(())
}
```

Run it with `cargo run --release`: without optimization one reading takes seconds instead of hundredths of a second.

It is pure Rust and also compiles for Android, Windows and WebAssembly. `Recognizer::from_bytes` takes a model built into your program.

## What `check` answers

| `ok` | `reason` | meaning |
|---|---|---|
| `true` | – | It passes. If `looksLike` (Python, Rust: `looks_like`) names a character, that one is even more probable: the drawing can be read either way. |
| `false` | `other` | It looks like the character in `looksLike`: the 千 above does not pass as 干. A forgotten stroke often ends here, because it makes another character: 王 without one is 土 or 三. |
| `false` | `incomplete` | Something is missing or out of place. `looksLike` may name a character that is more probable. |
| `false` | `empty` | Nothing is written. |
| `null` (Python, Rust: `None`) | `unknown` | The model does not know the expected character, or it is not a single character. |

## Options

| | JavaScript | Python | Rust |
|---|---|---|---|
| Choose only from these characters | `zh.recognize(strokes, { only: '千干王' })` | `hanjink.recognize(strokes, "zh", only="千干王")` | `zh.recognize(&strokes, 10, Some("千干王"))` |
| How many to list (10) | `zh.recognize(strokes, { count: 5 })` | `hanjink.recognize(strokes, "zh", count=5)` | `zh.recognize(&strokes, 5, None)` |
| How many of a hundred right drawings may be questioned: 1, 2 (default) or 5; the higher, the more mistakes are noticed | `zh.check(strokes, '千', { strictness: 5 })` | `hanjink.check(strokes, "千", "zh", strictness=5)` | `zh.check(&strokes, '千', 5)` |

An empty drawing gives an empty list.

## How well it reads

224,590 drawings of 3,755 common characters, written quickly with a pen by 60 people (the ICDAR 2013 competition set), and about 20,000 checks on a part of them. Every program chooses from the same 3,755 characters in the first two columns. In per cent:

| | right one first | among the first five | a look-alike noticed | a missing stroke noticed | right drawings questioned by mistake |
|---|---:|---:|---:|---:|---:|
| **hanjink**, `check` with `strictness` 5 | 97.4 | 99.7 | 96.0 | 89.7 | 4.4 |
| [Google ML Kit Digital Ink](https://developers.google.com/ml-kit/vision/digital-ink-recognition) | 97.1 | 99.7 | 96.9 | 36.1 | 3.3 |
| [PP-OCRv6 medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) | 79.1 | 94.0 | 94.0 | 58.4 | 21.1 |

**Against Google:** hanjink puts the right character first in 97.41 %, Google ML Kit in 97.09 % (+0.32 points; 0.17 to 0.51 over the 60 writers); no clear winner among the first five. ML Kit 19.0.0, with the model downloaded on 29 December 2026, ran in an emulator without time stamps. Google says that telling it the size of the writing area can improve accuracy; here, told a square around each drawing, it did a little worse (96.87 % first, 99.60 % among the first five), so the numbers above are the better ones, without it. Our training drawings come from the same laboratory and kind of pen, but from other people; what Google learned from is unknown. An earlier network of ours was measured on this set first and did not win. Published research networks reach 97.55 %, and 97.91 % when they adapt to the writer. Google's program runs only inside Android and iOS apps. It needs the strokes in the usual order and direction, hanjink does not ([measured](benchmark/README.md#traditional-and-japanese-beside-google)).

Google's and PaddlePaddle's programs only recognize; in the last three columns they question a drawing whenever the expected character is not their first guess. With the default `strictness` 2, hanjink questions 1.8 % of right drawings and notices 92.0 % of the look-alikes and 81.7 % of the missing strokes.

How it was measured, the other engines and what these numbers do not say: [benchmark/](benchmark/README.md). After one small download you can recount every table with one command.

### Traditional and Japanese

Measured by this project on writing that did not teach the models, with the default `strictness` 2, in per cent:

| | drawings | right one first | among the first ten | a look-alike noticed | a missing stroke noticed | right drawings questioned by mistake |
|---|---:|---:|---:|---:|---:|---:|
| traditional, common characters, pen | 171,330 | 97.9 | 99.8 | 95 | 80 | 1.4 |
| traditional, rare characters, pen | 32,249 | 98.1 | 99.7 | – | 78 | 1.3 |
| traditional, common characters, from pictures | 27,660 | 99.4 | 100.0 | 99 | 70 | 1.3 |
| traditional, rare characters, from pictures | 37,398 | 97.5 | 99.8 | – | 63 | 1.4 |
| kanji, pen, Chinese writers | 117,898 | 98.2 | 99.8 | 96 | 84 | 1.5 |
| kanji, written neatly | 3,907 | 99.7 | 99.9 | 98 | 89 | 0.6 |
| hiragana, 17 people | 782 | 97.6 | 99.9 | 100 | 94 | 6.0 |
| katakana, 17 people | 765 | 90.1 | 98.6 | 96 | 92 | 9.8 |

(– means that there were too few such drawings.)

What they cannot do:

- **Katakana is the weak point.** [LT8](https://huggingface.co/LT8/japanese-handwriting-onnx) reads it better: 92.8 % first on the same drawings. ソ and ン, コ and ユ get mixed up, and many kana are read as a kanji of nearly the same shape. Where you expect kana, let the program choose only from kana (`only`, see [Options](#options)); it then has 91.5 % in katakana.
- **`check` is hard on kana:** by default it questions 6 % of right hiragana and 10 % of right katakana.
- **Large and small kana, and characters such as ロ and 口,** look the same in a single drawing. The list shows both, the more common one first.
- **9,047 of the 13,074 traditional characters were learned only from pictures of handwriting.** A program traced the strokes, and nobody knows who wrote them, so the same person may be in the training and in the test: the numbers "from pictures" are better than they should be.
- **The pen drawings of traditional characters** come from the same collections as the simplified ones, so they cover only characters that both scripts write the same way.
- **Few Japanese people wrote for the Japanese model.** Most kanji were learned and measured on Chinese writers; 500 kanji were put together from parts of handwriting, and 153 characters come from fonts.

### What was not measured

Fingers and mice, and, except for 250 kanji by one person, the handwriting of learners. The missing strokes were taken away from complete drawings, not left out by people. Characters that people write alike when they write fast (己 and 已, 请 and 清) stay hard. Seven rare simplified characters (飏 袴 飖 䯄 嚱 䝙 㧑) were put together from parts of real handwriting; nobody's own writing of them was available.

## Try it

In the folder of this project:

```sh
python -m http.server
```

Open <http://localhost:8000/demo/>. What you write stays in the page.

### Collecting handwriting

Drawings by finger or mouse are what this project lacks most. <http://localhost:8000/demo/collect.html> asks a person for a hundred characters, a third of them from memory, and gives them a file to send back; it sends nothing itself. Put the same folder on any web server and send people the address. `?script=ja&chars=永国愛` asks for other characters, drawn as in Japan (`zh`, the default, or `zh-tw`); the page speaks English, Chinese, Japanese and Czech by the browser's language, or by `?lang=ja`.

The file is text with one drawing a line, as JSON:

| | |
|---|---|
| `char`, `strokes` | the character that was asked for; the strokes as `[x, y, milliseconds]` in a square of 1000 × 1000 |
| `pointer` | `touch`, `pen` or `mouse` |
| `memory`, `peeks` | whether it was written with the character hidden, and then how many times it was shown before |
| `width` | side of the square on the screen, in CSS pixels |
| `writer`, `id` | a random mark that keeps the drawings of one person together, and the number of the drawing |
| `publish` | whether the person allows the drawings to be published |

## How it works

The model draws the strokes as smooth lines into a 64 × 64 picture and a small convolutional network reads it. One output scores every character, a second one says how surely the drawing is the whole expected character. The two kinds of mistakes have separate thresholds, set on drawings that took no part in training or in the test. The file format is described in [models/](models/README.md).

## Licence

The code is under the [MIT licence](LICENSE). **The models are for non-commercial use only** (CC BY-NC-SA 4.0), because the handwriting they learned from is: [models/](models/README.md). The same terms hold for the drawings in `benchmark/samples/traditional-pictures.jsonl.gz`.
