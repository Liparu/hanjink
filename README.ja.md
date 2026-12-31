# hanjink

[English](README.md) · [中文](README.zh.md)

手書きの漢字や仮名一文字を画の座標から読み取り、書かれた字が目的の字になっているかを確かめます。サーバーは不要で、ブラウザ、Node、Python、Rust で動きます。文字の種類ごとに 17～23 MB の ONNX モデルと、小さなライブラリからなり、ウェブページではほかに ONNX Runtime（15 MB、圧縮時約 4 MB）を使います。

- **認識：** 画を渡すと、候補の字を可能性の高い順に返します。
- **確認：** 画と目的の字を渡すと、正しい、*「千」に見える*、*何かが足りない* のどれかを返します。字全体を見て判断するので、書き順、画数、線の向きは問いません。

読めるのは、日本語（`ja`）の漢字 3,237 字と仮名 177 字、中国語の簡体字（`zh`）7,220 字、繁体字（`zh-tw`）13,074 字です。

日本語と繁体字で苦手なこと：

- **カタカナは弱点です。** 17 人が書いた 765 字で、第一候補が正しかったのは 90.1 %、[LT8](https://huggingface.co/LT8/japanese-handwriting-onnx) は 92.8 % でした。仮名だけを書く場面では、`only` で候補を仮名に限ってください。
- 仮名の確認は厳しめです。初期設定では、正しく書かれたひらがなの 6 %、カタカナの 10 % を誤って疑います。
- 大きい仮名と小さい仮名、ロと口のように同じ形の字は、一文字だけでは区別できません。
- 漢字は主に中国の人が書いた字で学習し、測りました。日本の人が書いた字はわずかです。漢字 500 字は手書きの部品を組み合わせたもの、153 字はフォントから学んだものです。
- 繁体字 13,074 字のうち 9,047 字は、手書きの画像だけから学びました。画はプログラムがなぞったもので、書いた人がわからないため、この部分の測定結果は実際より良く出ています。

名前は hanzi（漢字の中国語読み）+ kanji（漢字）+ ink（インク）から来ています。

```html
<meta charset="utf-8">
<script src="ort/ort.wasm.min.js"></script>
<script type="module">
  import { load } from './js/hanjink.js';
  const zh = await load('zh', { models: './models/' });
  await zh.recognize(strokes);      // [{ char: '千', probability: 0.89 }, ...]
  await zh.check(strokes, '千');     // { ok: true, reason: null, looksLike: null, ... }
</script>
```

```python
import hanjink
hanjink.recognize(strokes, "zh")
hanjink.check(strokes, "千", "zh")
```

`js/`、`models/`、`demo/ort/` をサイトにコピーして使います。`strokes` は画の配列で、一画は点 `[x, y]` の配列です。y は下向きで、大きさと位置は自由です。

Python では `pip install .` でインストールします。三つのモデルも一緒に入ります。Node では `npm install --install-links path/to/this/folder` で、こちらも三つのモデルが入ります。

Rust 版は `rust/` にあり、使い方は同じです。使い方の詳細、測定結果、まだ測っていないことは[英語の説明](README.md)、ほかの認識プログラムとの比較は [benchmark/](benchmark/README.md) にあります。指やマウスで書いた字はまだ測っていません。`demo/collect.html` で字を集められます。百字（三分の一は見ないで）を書いてもらい、最後に一つのファイルができます。ページは何も送信しません。

コードは MIT ライセンスです。モデルは非商用に限ります（[models/](models/README.md)）。
