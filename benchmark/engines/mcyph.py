"""cnn_chinese_hw (LGPL-2.1) with the checkpoint hw_model.pt that lies in its repository.

The published code imports a module that is not published (iso_tools); it only labels the loaded files, so an empty stand-in is enough."""
import sys
import types

import numpy as np

from . import DATA, Dense


class Engine(Dense):
    title, where = "cnn_chinese_hw", "github.com/mcyph/cnn_chinese_hw"

    def __init__(self):
        for name in ("iso_tools", "iso_tools.inference", "iso_tools.inference.artifacts"):
            sys.modules[name] = types.ModuleType(name)
        sys.modules["iso_tools.inference.artifacts"].LoadIdentity = type("LoadIdentity", (), {"__init__": lambda *a: None, "complete": lambda *a: None})
        sys.path.append(str(DATA / "repos" / "cnn_chinese_hw"))
        import torch
        torch.set_num_threads(1)
        from cnn_chinese_hw.recognizer.recognizer import HandwritingRecognizer
        self.own = HandwritingRecognizer()
        self.chars = [chr(o) for o in self.own.vocab]
        self.at = {o: i for i, o in enumerate(self.own.vocab)}

    def scores(self, strokes):
        out = np.zeros(len(self.chars))
        for score, code in self.own.get_candidates_list([[tuple(p) for p in s] for s in strokes], len(self.chars)):
            out[self.at[code]] = score
        return np.log(out + 1e-30)
