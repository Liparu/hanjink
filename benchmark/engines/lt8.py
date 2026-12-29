"""LT8/japanese-handwriting-onnx (weights under the terms of the ETL Character Database): a 128 pixel grey image, everything else is in the model."""
import json

import numpy as np

from . import DATA, Dense, picture, session


class Engine(Dense):
    title, where, script = "LT8 japanese-handwriting-onnx", "huggingface.co/LT8/japanese-handwriting-onnx", "ja"

    def __init__(self):
        self.net = session(DATA / "lt8" / "model.fp16.onnx")
        self.chars = [e["char"] for e in json.loads((DATA / "lt8" / "labels.json").read_text(encoding="utf-8"))]

    def scores(self, strokes):
        z = self.net.run(["logits"], {"input": picture(strokes, 128, 12, 5).astype(np.float32)[None, None]})[0][0].astype(np.float64)
        return z - z.max() - np.log(np.exp(z - z.max()).sum())
