# hanjink mini

[hanjink-mini.html](hanjink-mini.html) is one page that reads a handwritten Chinese character. Open it, write with a finger, a pen or a mouse, and choose one of ten suggestions to copy it. It knows the same 7,220 simplified characters as the full model.

The file is the whole program, model included. It loads nothing, sends nothing and uses no library, so it works from a disk, without a server and without a network.

## Opening it

- **On a computer:** save the file and double-click it.
- **On Android:** save the file, open *Files*, then *Downloads*, and tap `hanjink-mini.html`. When the phone asks what to open it with, choose Chrome. The other choice, *HTML Viewer*, only shows the page and does not run it.

It only suggests. Whether a drawing is a given character, whole and correct, is a question for the [full model](../README.md).

## How well it reads

5,000 drawings from each of three collections, by people from whom neither network learned and on whom nothing was tuned. The page and the full model read the same drawings; how often the right character came first, and among the first ten, in per cent:

| | mini: first | first ten | full model: first | first ten |
|---|---:|---:|---:|---:|
| common characters, pen, 60 people (OLHWDB 1.1) | 94.1 | 99.2 | 96.9 | 99.6 |
| rarer characters, pen, 60 people (OLHWDB 1.2) | 95.4 | 99.4 | 97.3 | 99.7 |
| tablet, 11 people (HIT-OR3C) | 98.8 | 99.9 | 99.4 | 100.0 |

The file has 910,041 bytes. In Chromium on a busy computer one reading took 62 milliseconds, one in twenty more than 140.

**Tried:** Chromium and Firefox on Linux, and Chrome 109 on Android 13 in an emulator, all of them without a network. **Not tried:** Safari, iPhones, and a real phone.

## How it works

- **Drawing.** The strokes become the same 64 × 64 picture that the full model reads: how close each point is to the nearest line, and which way that line runs. The order and the direction of the strokes play no part.
- **Network.** 1.2 million weights in separable convolutions turn the picture into 192 numbers. Each character has a row of 192 signs, and the characters whose rows agree best are the suggestions. The network learned from the answers of the full one. Like there, the 3,465 characters outside the common 3,755 are held back a little, and 日 comes before 曰, which is drawn the same way.
- **Packing.** Weights are whole numbers from −7 to 7, a few layers use −127 to 127, and the rows of the characters one bit each. An arithmetic coder writes them directly in the 94 printable characters of ASCII. 6,763 of the characters are the national standard GB 2312, which every browser can list by itself; only the other 457 are written out.

## Making it

```sh
pip install numpy numba
python mini/pack.py mini-zh          # mini-zh.json and mini-zh.bin from the training -> hanjink-mini.html
node mini/test.mjs mini/hanjink-mini.html drawings.json      # does it compute what the training computed?
python mini/measure.py               # reads the benchmark with the page itself in Chromium and Firefox, beside the full model
```

[net.js](net.js) is everything that computes, [page.html](page.html) the page around it.

## Licence

The code is under the [MIT licence](../LICENSE). The model inside the page is for non-commercial use only, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), like the full one; what both learned from, and its terms, is in [models/](../models/README.md).
