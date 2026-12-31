# hanjink

[English](README.md) · [日本語](README.ja.md)

根据笔画识别单个手写汉字或假名，并检查写出来的字是不是应该写的那个字。可在浏览器、Node、Python 和 Rust 中运行，不需要服务器：每种文字一个 17 至 23 MB 的 ONNX 模型，加一个小型库（网页中另需 15 MB 的 ONNX Runtime，压缩后约 4 MB）。

- **识别：** 输入笔画，得到按可能性排列的候选字。
- **检查：** 输入笔画和应写的字，得到结论：正确、*看起来像“千”*，或*缺少了什么*。程序看的是整个字，与笔顺、笔画数和运笔方向无关。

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
