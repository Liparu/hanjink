# hanjink

[English](README.md) · [日本語](README.ja.md)

根据笔画识别单个手写汉字，并检查写出来的字是不是应该写的那个字。可在浏览器、Node、Python 和 Rust 中运行，不需要服务器：一个 19 MB 的 ONNX 模型加一个小型库（网页中另需 15 MB 的 ONNX Runtime，压缩后约 4 MB）。

- **识别：** 输入笔画，得到按可能性排列的候选字。
- **检查：** 输入笔画和应写的字，得到结论：正确、*看起来像“千”*，或*缺少了什么*。程序看的是整个字，与笔顺、笔画数和运笔方向无关。

目前认识 7,220 个简体字，繁体字和日文正在训练中。

名称来自 hanzi（汉字）+ kanji（日文汉字）+ ink（墨水）。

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

把 `js/`、`models/` 和 `demo/ort/` 复制到网站即可。`strokes` 是笔画的列表，每一笔是点 `[x, y]` 的列表，y 向下增大，大小和位置不限。

Rust 版本在 `rust/` 中，接口相同。安装方法、测试结果和尚未测量的内容见[英文说明](README.md)，与其他识别程序的比较见 [benchmark/](benchmark/README.md)。手指和鼠标书写还没有测量过；可以用 `demo/collect.html` 收集笔迹：页面会请人写一百个字，其中三分之一凭记忆写，最后得到一个文件；页面本身不发送任何内容。

代码采用 MIT 许可证，模型仅限非商业使用，见 [models/](models/README.md)。
