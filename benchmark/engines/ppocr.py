"""PP-OCRv6 medium, text recognition (PaddlePaddle, Apache-2.0). It reads images, so the strokes are drawn as one 48 pixel high cell;
the score of a character is its highest log-probability along the line."""
import numpy as np

from . import DATA, Dense, picture, session


class Engine(Dense):
    title, where = "PP-OCRv6 medium", "huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx"

    def __init__(self):
        import yaml
        self.net = session(DATA / "ppocr" / "inference.onnx", arena=False)
        self.chars = yaml.safe_load((DATA / "ppocr" / "inference.yml").read_text(encoding="utf-8"))["PostProcess"]["character_dict"] + [" "]

    def scores(self, strokes):
        x = np.zeros((1, 3, 48, 320), np.float32)  # PaddleOCR itself fills short lines up with zeros
        x[:, :, :, :48] = (picture(strokes, 48, 5, 2.6) / 255 - 0.5) / 0.5
        out = self.net.run(None, {self.net.get_inputs()[0].name: x})[0][0]
        return out[:, 1:].max(0)
