# hanjink

[English](README.md) · [日本語](README.ja.md)

**手写汉字和假名识别，还能看出字写错了没有。** 一切都在本机完成，可在浏览器、Node、Python 和 Rust 中运行：不需要服务器，不需要账号，写的内容不会发送到任何地方。

![手写的“千”、候选字，以及与“干”的对照检查](docs/demo.png)

- **比 Google ML Kit 更准：** 在 224,590 个快速书写的常用简体字样本上，首选正确率为 97.4 %，Google 为 97.1 %。差距不大，但很稳定：60 位书写者中，45 位的字由 hanjink 领先，12 位由 Google 领先。
- **不只认字，还能找错：** 告诉它应写哪个字，它会回答正确、*看起来像“千”*，或*缺少了什么*。在最严格的设置下，能发现 96 % 的形近字错误和 90 % 的漏笔，同时会误疑 4 % 写对的字（简体字）；只看 Google 的首选结果，近三分之二的漏笔都发现不了。
- **怎么写都行：** 不限笔顺和运笔方向，连笔也可以。把 3,000 个手写样本的笔画顺序打乱，并把约一半笔画反向之后，Google 的正确率从 97.0 % 降到 6.5 %，hanjink 仍为 97.9 %。
- **容易接入：** 每种文字一个 17 至 23 MB 的模型，加一个小型库，基于 ONNX Runtime（网页中另需 15 MB，压缩后约 4 MB；Rust 版不需要）。
- **也可以不用库：** [hanjink mini](mini/README.md) 把简体字识别放进一个 0.9 MB 的网页，[kana.py](kana/README.md) 用一个 27 kB 的 Python 文件识别假名。两者只给出候选字，不做检查，准确率也低于完整模型。

认识 7,220 个简体字（`zh`）、13,074 个繁体字（`zh-tw`），以及日文的 3,237 个汉字和 177 个假名（`ja`）。

繁体字和日文的不足：

- 13,074 个繁体字中有 9,047 个只从手写图片中学过：笔画由程序描出，书写者不明，同一个人可能既在训练又在测试中，所以这部分的测试成绩偏高。
- 片假名是弱项：在 17 个人写的 765 个字中，首选正确率为 90.1 %，[LT8](https://huggingface.co/LT8/japanese-handwriting-onnx) 为 92.8 %。如果只会出现假名，请用 `only` 把候选限定为假名。
- 检查假名时偏严：默认设置下，写对的平假名有 6 %、片假名有 10 % 会被误判为有问题。
- 日文汉字主要由中国人书写的样本训练和测试，日本人写的样本很少。

名称来自 hanzi（汉字）+ kanji（日文汉字）+ ink（墨水）。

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

把 `js/`、`models/` 和 `demo/ort/` 复制到网站即可。`strokes` 是笔画的列表，每一笔是点 `[x, y]` 的列表，y 向下增大，大小和位置不限。

Python 用 `pip install .` 安装，三个模型会一并装好。Node 用 `npm install --install-links path/to/this/folder` 安装，同样自带三个模型。

Rust 版本在 `rust/` 中，接口相同。详细用法、测试结果和尚未测量的内容见[英文说明](README.md)，与其他识别程序的比较见 [benchmark/](benchmark/README.md)。手指和鼠标书写还没有测量过；可以用 `demo/collect.html` 收集笔迹：页面会请人写一百个字，其中三分之一凭记忆写，最后得到一个文件；页面本身不发送任何内容。

代码采用 MIT 许可证，模型仅限非商业使用，见 [models/](models/README.md)。
