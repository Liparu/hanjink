# Results

Made by `python benchmark/run.py`. How it is measured and what the numbers do not say: [README.md](README.md). All numbers but the times are per cent.

## Recognizing: 3,600 drawings, 60 writers

| Engine | first of 3,755 | in 5 | in 10 | worst / median / best writer | first of all it knows | in 5 | in 10 | ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **hanjink** (this repository) | 97.3 | 99.7 | 99.8 | 68.3 / 98.3 / 100.0 | 97.0 | 99.7 | 99.8 | 24 |
| [Google ML Kit Digital Ink, zh-Hani-CN](https://developers.google.com/ml-kit/vision/digital-ink-recognition) | 97.3 | 99.5 | 99.7 | 78.3 / 98.3 / 100.0 | 97.1 | 99.5 | 99.7 | 12 |
| the same, told the size of the writing area | 96.9 | 99.5 | 99.6 | 78.3 / 98.3 / 100.0 | 96.6 | 99.5 | 99.7 | 31 |
| [PP-OCRv6 medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) | 79.2 | 93.7 | 96.1 | 28.3 / 81.7 / 96.7 | 78.7 | 93.1 | 95.8 | 167 |
| [HanziLookupJS, data `mmah`](https://github.com/gugray/HanziLookupJS) | 4.8 | 8.2 | 9.6 | 0.0 / 1.7 / 28.3 | 3.7 | 6.8 | 8.2 | 3 |
| [HanziLookupJS, data `orig`](https://github.com/gugray/HanziLookupJS) | 2.1 | 4.4 | 5.8 | 0.0 / 1.7 / 15.0 | 1.6 | 3.8 | 4.8 | 2 |
| [cnn_chinese_hw](https://github.com/mcyph/cnn_chinese_hw) | 9.8 | 17.3 | 21.1 | 0.0 / 6.7 / 55.0 | 7.3 | 12.9 | 15.9 | 60 |

## Recognizing: the whole competition set, 224,590 drawings, 60 writers

| Engine | first of 3,755 | in 5 | in 10 | worst / median / best writer | first of all it knows | in 5 | in 10 | ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **hanjink** (this repository) | 97.4 | 99.7 | 99.8 | 82.8 / 98.2 / 99.5 | 97.1 | 99.6 | 99.8 | 27 |
| [Google ML Kit Digital Ink, zh-Hani-CN](https://developers.google.com/ml-kit/vision/digital-ink-recognition) | 97.1 | 99.7 | 99.8 | 78.6 / 97.9 / 99.5 | 96.9 | 99.6 | 99.8 | 13 |
| the same, told the size of the writing area | 96.9 | 99.6 | 99.7 | 78.2 / 97.7 / 99.4 | 96.6 | 99.6 | 99.8 | 17 |
| [PP-OCRv6 medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) | 79.1 | 94.0 | 96.4 | 40.8 / 82.1 / 92.8 | 78.5 | 93.5 | 96.0 | 143 |
| [HanziLookupJS, data `mmah`](https://github.com/gugray/HanziLookupJS) | 5.0 | 8.8 | 10.5 | 0.0 / 2.2 / 32.4 | 4.0 | 7.3 | 8.9 | 4 |
| [HanziLookupJS, data `orig`](https://github.com/gugray/HanziLookupJS) | 2.1 | 4.4 | 5.8 | 0.0 / 0.8 / 14.0 | 1.7 | 3.6 | 4.7 | 2 |
| [cnn_chinese_hw](https://github.com/mcyph/cnn_chinese_hw) | 9.7 | 17.5 | 21.4 | 0.2 / 6.1 / 46.3 | 7.2 | 13.2 | 16.2 | 56 |

With the choice limited to the 3,755 characters, hanjink against Google ML Kit:

|  | hanjink | Google | difference in points | 95% writer-bootstrap confidence interval | writers with whom hanjink / Google is ahead |
| --- | ---: | ---: | ---: | ---: | ---: |
| first | 97.41 | 97.09 | +0.32 | +0.17 to +0.51 | 45 / 12 |
| in 5 | 99.68 | 99.66 | +0.02 | -0.01 to +0.06 | 26 / 25 |

With the choice limited to the 3,755 characters, hanjink against Google ML Kit told the size of the writing area:

|  | hanjink | Google | difference in points | 95% writer-bootstrap confidence interval | writers with whom hanjink / Google is ahead |
| --- | ---: | ---: | ---: | ---: | ---: |
| first | 97.41 | 96.87 | +0.54 | +0.39 to +0.74 | 57 / 2 |
| in 5 | 99.68 | 99.60 | +0.08 | +0.03 to +0.14 | 39 / 15 |

## Checking a character against the one it should be

9,000 right drawings, 9,284 drawings of a look-alike (未 for 末), 2,380 right drawings with one stroke taken away.

By the ranked list alone, for every engine the same way:

| Engine | questioned when the expected one is not | right, questioned | swaps caught | missing stroke caught |
| --- | --- | ---: | ---: | ---: |
| **hanjink** (this repository) | first | 3.0 | 96.7 | 34.2 |
|  | among the first 3 | 0.5 | 38.6 | 21.3 |
| [Google ML Kit Digital Ink, zh-Hani-CN](https://developers.google.com/ml-kit/vision/digital-ink-recognition) | first | 3.3 | 96.9 | 36.1 |
|  | among the first 3 | 0.6 | 31.8 | 22.5 |
| the same, told the size of the writing area | first | 3.6 | 96.7 | 37.4 |
|  | among the first 3 | 0.6 | 32.9 | 23.2 |
| [PP-OCRv6 medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) | first | 21.1 | 94.0 | 58.4 |
|  | among the first 3 | 9.4 | 55.7 | 42.4 |
| [HanziLookupJS, data `mmah`](https://github.com/gugray/HanziLookupJS) | first | 95.8 | 98.7 | 98.7 |
|  | among the first 3 | 93.7 | 96.5 | 97.9 |
| [HanziLookupJS, data `orig`](https://github.com/gugray/HanziLookupJS) | first | 98.4 | 99.4 | 99.5 |
|  | among the first 3 | 97.1 | 98.4 | 99.3 |
| [cnn_chinese_hw](https://github.com/mcyph/cnn_chinese_hw) | first | 92.9 | 98.7 | 95.9 |
|  | among the first 3 | 88.9 | 94.8 | 92.7 |

By the lead of the expected character over the best other one, for engines that give scores; the threshold is set so that this share of right drawings is questioned:

| Engine | swaps caught at 1 % | at 2 % | at 5 % | missing stroke caught at 1 % | at 2 % | at 5 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **hanjink** (this repository) | 86.8 | 94.7 | 97.2 | 14.0 | 27.5 | 44.5 |
| [PP-OCRv6 medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) | 40.5 | 50.8 | 68.5 | 4.1 | 7.1 | 15.8 |
| [cnn_chinese_hw](https://github.com/mcyph/cnn_chinese_hw) | 1.3 | 2.6 | 6.6 | 0.6 | 1.7 | 3.9 |

`check` as it ships, with both of its thresholds, which were chosen on other writers:

| Strictness | right, questioned | right look-alikes, questioned | swaps caught | swaps named as another character | missing stroke caught |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.0 | 2.4 | 87.1 | 85.7 | 68.9 |
| 2 | 1.8 | 3.5 | 92.0 | 91.6 | 81.7 |
| 5 | 4.4 | 6.9 | 96.0 | 95.9 | 89.7 |

## Traditional characters

| Engine | pen (3,000): first | in 5 | pictures, common characters (1,297): first | in 5 | pictures, rare characters (1,703): first | in 5 | ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **hanjink** (this repository) | 97.9 | 99.5 | 99.2 | 99.8 | 97.1 | 99.5 | 15 |
| [Google ML Kit Digital Ink, zh-Hani-TW](https://developers.google.com/ml-kit/vision/digital-ink-recognition) | 97.0 | 99.4 | 8.2 | 16.2 | 0.9 | 2.8 | 50 |
| the same, told the size of the writing area | 96.9 | 99.4 | 7.9 | 16.2 | 1.2 | 2.8 | 55 |
| [Google ML Kit Digital Ink, zh-Hani-HK](https://developers.google.com/ml-kit/vision/digital-ink-recognition) | 97.0 | 99.4 | 8.2 | 16.2 | 0.9 | 2.9 | 45 |
| the same, told the size of the writing area | 96.9 | 99.4 | 7.9 | 16.2 | 1.2 | 2.8 | 45 |
| [PP-OCRv6 medium](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) | 60.0 | 81.4 | 80.4 | 93.5 | 14.5 | 29.8 | 155 |

A program made the strokes of the pictures, so their order and direction are not those of the hand. Google's recognizer depends on both, and its numbers for pictures do not say how well it reads: [README.md](README.md#traditional-and-japanese-beside-google).

## Japanese

| Engine | kanji, one native writer (250): first | in 5 | kanji, one learner (250): first | in 5 | hiragana, 5 people (230): first | in 5 | katakana, 5 people (225): first | in 5 | ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **hanjink** (this repository) | 99.2 | 99.6 | 100.0 | 100.0 | 99.1 | 100.0 | 88.0 | 97.8 | 14 |
| [Google ML Kit Digital Ink, ja](https://developers.google.com/ml-kit/vision/digital-ink-recognition) | 99.2 | 99.6 | 98.4 | 100.0 | 80.4 | 95.7 | 47.1 | 66.7 | 10 |
| the same, told the size of the writing area | 99.2 | 99.6 | 98.4 | 100.0 | 78.3 | 94.8 | 45.3 | 66.7 | 13 |
| [LT8 japanese-handwriting-onnx](https://huggingface.co/LT8/japanese-handwriting-onnx) | 99.6 | 99.6 | 100.0 | 100.0 | 91.3 | 100.0 | 89.8 | 99.6 | 14 |
| [mini-kanji](https://github.com/ynishi2014/mini-kanji) | 99.6 | 100.0 | 99.6 | 100.0 | 99.1 | 99.6 | 86.7 | 95.6 | 3 |
