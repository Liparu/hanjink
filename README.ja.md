# hanjink

[English](README.md) · [中文](README.zh.md)

手書きの漢字一文字を画の座標から読み取り、書かれた字が目的の字になっているかを確かめます。サーバーは不要で、ブラウザ、Node、Python、Rust で動きます。19 MB の ONNX モデルと小さなライブラリからなり、ウェブページではほかに ONNX Runtime（15 MB、圧縮時約 4 MB）を使います。

- **認識：** 画を渡すと、候補の字を可能性の高い順に返します。
- **確認：** 画と目的の字を渡すと、正しい、*「千」に見える*、*何かが足りない* のどれかを返します。字全体を見て判断するので、書き順、画数、線の向きは問いません。

いま読めるのは中国語の簡体字 7,220 字です。**日本語と繁体字は学習中で、まだ入っていません。**

名前は hanzi（漢字の中国語読み）+ kanji（漢字）+ ink（インク）から来ています。

```html
<meta charset="utf-8">
<script src="ort/ort.wasm.min.js"></script>
<script type="module">
  import { load } from './js/hanjink.js';
  const zh = await load('zh', { models: './models/' });
  await zh.recognize(strokes);      // [{ char: '千', probability: 0.75 }, ...]
  await zh.check(strokes, '千');     // { ok: true, reason: null, looksLike: null, ... }
</script>
```

```python
import hanjink
hanjink.recognize(strokes, "zh")
hanjink.check(strokes, "千", "zh")
```

`js/`、`models/`、`demo/ort/` をサイトにコピーして使います。`strokes` は画の配列で、一画は点 `[x, y]` の配列です。y は下向きで、大きさと位置は自由です。

Rust 版は `rust/` にあり、使い方は同じです。使い方の詳細、測定結果、まだ測っていないことは[英語の説明](README.md)、ほかの認識プログラムとの比較は [benchmark/](benchmark/README.md) にあります。指やマウスで書いた字はまだ測っていません。`demo/collect.html` で字を集められます。百字（三分の一は見ないで）を書いてもらい、最後に一つのファイルができます。ページは何も送信しません。

コードは MIT ライセンスです。モデルは非商用に限ります（[models/](models/README.md)）。
