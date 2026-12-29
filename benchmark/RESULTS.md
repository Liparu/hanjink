# Results

Made by `python benchmark/run.py`. How it is measured and what the numbers do not say: [README.md](README.md). All numbers but the times are per cent.

## Recognizing: 3,600 drawings, 60 writers

| Engine | first | in 5 | in 10 | first of 3,755 | in 5 | in 10 | worst / median / best writer | ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **hanjink** (this repository) | 96.5 | 99.4 | 99.8 | 97.0 | 99.6 | 99.8 | 73.3 / 98.3 / 100.0 | 12 |
| [Google ML Kit Digital Ink, zh-Hani-CN](https://developers.google.com/ml-kit/vision/digital-ink-recognition) | 97.1 | 99.5 | 99.7 | 97.3 | 99.5 | 99.7 | 78.3 / 98.3 / 100.0 | 12 |
| [PP-OCRv6 medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) | 78.1 | 92.3 | 95.4 | 79.2 | 93.7 | 96.1 | 28.3 / 81.7 / 96.7 | 73 |
| [HanziLookupJS, data `mmah`](https://github.com/gugray/HanziLookupJS) | 3.7 | 6.8 | 8.2 | 4.8 | 8.2 | 9.6 | 0.0 / 1.7 / 28.3 | 2 |
| [HanziLookupJS, data `orig`](https://github.com/gugray/HanziLookupJS) | 1.6 | 3.8 | 4.8 | 2.1 | 4.4 | 5.8 | 0.0 / 1.7 / 15.0 | 2 |
| [cnn_chinese_hw](https://github.com/mcyph/cnn_chinese_hw) | 7.2 | 12.8 | 15.6 | 9.8 | 17.3 | 21.1 | 0.0 / 6.7 / 55.0 | 52 |

## Recognizing: the whole competition set, 224,590 drawings, 60 writers

| Engine | first | in 5 | in 10 | first of 3,755 | in 5 | in 10 | worst / median / best writer | ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **hanjink** (this repository) | 96.6 | 99.6 | 99.8 | 97.1 | 99.6 | 99.8 | 80.6 / 98.1 / 99.6 | 12 |
| [Google ML Kit Digital Ink, zh-Hani-CN](https://developers.google.com/ml-kit/vision/digital-ink-recognition) | 96.8 | 99.6 | 99.8 | 97.1 | 99.7 | 99.8 | 78.6 / 97.9 / 99.5 | 13 |
| [PP-OCRv6 medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) | 77.8 | 92.9 | 95.5 | 79.1 | 94.0 | 96.4 | 40.8 / 82.1 / 92.8 | 91 |
| [HanziLookupJS, data `mmah`](https://github.com/gugray/HanziLookupJS) | 4.0 | 7.3 | 8.9 | 5.0 | 8.8 | 10.5 | 0.0 / 2.2 / 32.4 | 3 |
| [HanziLookupJS, data `orig`](https://github.com/gugray/HanziLookupJS) | 1.7 | 3.6 | 4.7 | 2.1 | 4.4 | 5.8 | 0.0 / 0.8 / 14.0 | 2 |
| [cnn_chinese_hw](https://github.com/mcyph/cnn_chinese_hw) | 7.1 | 13.1 | 16.0 | 9.7 | 17.5 | 21.4 | 0.2 / 6.1 / 46.3 | 26 |

First place, hanjink minus Google ML Kit: -0.21 points; 95 % range over the writers -0.35 to -0.08; hanjink ahead with 22 writers, Google with 36.

## Checking a character against the one it should be

9,000 right drawings, 9,284 drawings of a look-alike (未 for 末), 2,380 right drawings with one stroke taken away.

By the ranked list alone, for every engine the same way:

| Engine | questioned when the expected one is not | right, questioned | swaps caught | missing stroke caught |
| --- | --- | ---: | ---: | ---: |
| **hanjink** (this repository) | first | 3.6 | 96.6 | 34.6 |
|  | among the first 3 | 0.7 | 41.1 | 21.2 |
| [Google ML Kit Digital Ink, zh-Hani-CN](https://developers.google.com/ml-kit/vision/digital-ink-recognition) | first | 3.3 | 96.9 | 36.1 |
|  | among the first 3 | 0.6 | 32.6 | 22.5 |
| [PP-OCRv6 medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) | first | 21.7 | 94.2 | 58.7 |
|  | among the first 3 | 10.2 | 58.4 | 43.1 |
| [HanziLookupJS, data `mmah`](https://github.com/gugray/HanziLookupJS) | first | 95.8 | 98.7 | 98.7 |
|  | among the first 3 | 93.7 | 96.5 | 97.9 |
| [HanziLookupJS, data `orig`](https://github.com/gugray/HanziLookupJS) | first | 98.4 | 99.4 | 99.5 |
|  | among the first 3 | 97.1 | 98.4 | 99.3 |
| [cnn_chinese_hw](https://github.com/mcyph/cnn_chinese_hw) | first | 93.0 | 98.8 | 95.9 |
|  | among the first 3 | 89.0 | 94.9 | 92.8 |

By the lead of the expected character over the best other one, for engines that give scores; the threshold is set so that this share of right drawings is questioned:

| Engine | swaps caught at 1 % | at 2 % | at 5 % | missing stroke caught at 1 % | at 2 % | at 5 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **hanjink** (this repository) | 83.8 | 93.0 | 96.8 | 14.3 | 25.1 | 41.8 |
| [PP-OCRv6 medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) | 38.7 | 48.7 | 67.5 | 3.8 | 6.6 | 15.1 |
| [cnn_chinese_hw](https://github.com/mcyph/cnn_chinese_hw) | 1.0 | 2.0 | 5.4 | 0.0 | 0.0 | 0.2 |

`check` as it ships, with both of its thresholds, which were chosen on other writers:

| Strictness | right, questioned | right look-alikes, questioned | swaps caught | swaps named as another character | missing stroke caught |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8 | 2.5 | 84.0 | 79.8 | 63.7 |
| 2 | 1.5 | 2.6 | 87.7 | 87.1 | 73.2 |
| 5 | 3.6 | 5.3 | 94.2 | 94.1 | 84.3 |

## Japanese

| Engine | kanji, native writer (250): first | in 5 | kanji, learner (250): first | in 5 | kana, 5 writers (455): first | in 5 | ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Google ML Kit Digital Ink, ja](https://developers.google.com/ml-kit/vision/digital-ink-recognition) | 99.2 | 99.6 | 98.4 | 100.0 | 64.0 | 81.3 | 10 |
| [LT8 japanese-handwriting-onnx](https://huggingface.co/LT8/japanese-handwriting-onnx) | 99.6 | 99.6 | 100.0 | 100.0 | 90.5 | 99.8 | 14 |
| [mini-kanji](https://github.com/ynishi2014/mini-kanji) | 99.6 | 100.0 | 99.6 | 100.0 | 93.0 | 97.6 | 3 |
