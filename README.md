# hanjink

[中文](README.zh.md) · [日本語](README.ja.md)

Reads one handwritten Chinese character from its pen strokes, and checks whether a drawing really is the character it should be. It runs in the browser, in Node, in Python and in Rust, without a server: a 19 MB model and a small library on top of ONNX Runtime (in a web page another 15 MB, 4 MB compressed; the Rust one needs no runtime).

![A handwritten 千 with the list of what it may be, checked against 干](docs/demo.png)

- **Recognize:** strokes in, a ranked list of characters out.
- **Check:** strokes and the expected character in, a verdict out: it passes, *looks like 千*, or *something is missing*. Where two characters are written nearly alike, both may pass, and the verdict names the more probable one. The whole drawing is judged at once, so the order, the number and the direction of the strokes play no part. (To teach stroke order, use [Hanzi Writer](https://hanziwriter.org), which checks stroke by stroke.)

It knows 7,220 simplified characters. Traditional and Japanese are in training.

Only kana? [kana/](kana/README.md) reads them with a single 27 kB Python file.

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
    const found = await zh.recognize(pad.strokes);                         // [{ char: '千', probability: 0.75 }, ...]
    const verdict = await zh.check(pad.strokes, '千');                      // { ok: true, reason: null, looksLike: null, ... }
    document.getElementById('found').textContent = found.map(f => f.char).join(' ');
    document.getElementById('verdict').textContent = JSON.stringify(verdict);
  });
  document.getElementById('clear').onclick = () => pad.clear();            // pad.undo() takes the last stroke back
</script>
```

This is a whole page: write 千 in the square. `demo/pad.js` collects the strokes from a finger, a pen or a mouse; you can also bring your own. `pad.strokes` is an array of strokes, each an array of points `[x, y]`, with y growing downwards; any size and position.

### With npm

`npm install --install-links path/to/this/folder` brings ONNX Runtime along.

- **In Node:** `import { load } from 'hanjink-js'; const zh = await load('zh');`
- **With a bundler** such as Vite: copy `models/` to the folder that is served as it is (`public/models/`) and call `await load('zh', { models: '/models/' })`.

## In Python

```sh
pip install .
```

```python
import hanjink

strokes = [[(82, 18), (60, 30), (34, 38)], [(18, 52), (50, 50), (88, 47)], [(52, 34), (52, 60), (51, 92)]]
hanjink.recognize(strokes, "zh")      # [('千', 0.75), ('干', 0.14), ...]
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
    println!("{:?}", zh.recognize(&strokes, 10, None)?);   // [('千', 0.75), ('干', 0.14), ...]
    println!("{:?}", zh.check(&strokes, '千', 2)?);         // Verdict { ok: Some(true), reason: None, ... }
    Ok(())
}
```

Run it with `cargo run --release`: without optimization one reading takes seconds instead of hundredths of a second.

It is pure Rust and also compiles for Android, Windows and WebAssembly. `Recognizer::from_bytes` takes a model built into your program.

## What `check` answers

| `ok` | `reason` | meaning |
|---|---|---|
| `true` | – | It passes. If `looksLike` (Python, Rust: `looks_like`) names a character, that one is even more probable: the drawing can be read either way. The 千 above also passes as 干, with `looksLike` 千. |
| `false` | `other` | It looks like the character in `looksLike`. A forgotten stroke often ends here, because it makes another character: 王 without one is 土 or 三. |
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

224,590 characters written quickly with a pen by 60 people of whom this model has seen nothing (the ICDAR 2013 competition set; what the other two learned from is not known), and about 20,000 checks on a part of them, in per cent:

| | right one first | among the first ten | a look-alike noticed | a missing stroke noticed | right drawings questioned by mistake |
|---|---:|---:|---:|---:|---:|
| **hanjink**, `check` with `strictness` 5 | 96.6 | 99.8 | 94.2 | 84.3 | 3.6 |
| [Google ML Kit Digital Ink](https://developers.google.com/ml-kit/vision/digital-ink-recognition) | 96.8 | 99.8 | 96.9 | 36.1 | 3.3 |
| [PP-OCRv6 medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) | 77.8 | 95.5 | 94.2 | 58.7 | 21.7 |

Google's recognizer finds the right character slightly more often, by 0.2 points. It runs only inside Android and iOS apps. Google's and PaddlePaddle's programs only recognize; in the last three columns they question a drawing whenever the expected character is not their first guess. With the default `strictness` 2, hanjink questions 1.5 % of right drawings and notices 87.7 % of the look-alikes and 73.2 % of the missing strokes.

How it was measured, the other engines and what these numbers do not say: [benchmark/](benchmark/README.md). After one small download you can recount every table with one command.

**Not measured:** fingers and mice, and the handwriting of learners. The missing strokes were taken away from complete drawings, not left out by people. Characters that people write alike when they write fast (己 and 已, 请 and 清) stay hard. Seven rare characters (飏 袴 飖 䯄 嚱 䝙 㧑) were put together from parts of real handwriting; nobody's own writing of them was available.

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

The model draws the strokes as smooth lines into a 64 × 64 picture and a small convolutional network reads it. One output scores every character, a second one says how surely the drawing is the whole expected character. The two kinds of mistakes have separate thresholds, set on writers who took no part in training or in the test. The file format is described in [models/](models/README.md).

## Licence

The code is under the [MIT licence](LICENSE). **The models are for non-commercial use only** (CC BY-NC-SA 4.0), because the handwriting they learned from is: [models/](models/README.md).
