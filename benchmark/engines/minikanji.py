"""mini-kanji (code MIT, weights CC BY-SA 4.0): Japanese, returns at most 8 characters."""
from . import Node


class Engine(Node):
    title, where, script_file, script = "mini-kanji", "github.com/ynishi2014/mini-kanji", "minikanji.mjs", "ja"
