"""Whole-number weights -> the text in kana.py. pack(rows) is read back by kana.unpack(text, sizes)."""


def pack(rows):
    """Adaptive arithmetic code. `low` is one exact large number, so nothing ever has to be carried over."""
    low, span, odds, count = 0, 1, {}, 0

    def bit(key, yes):
        nonlocal low, span, count
        while span < 94 ** 6:
            low, span, count = low * 94, span * 94, count + 1
        p, seen = odds.get(key, (.5, 2))
        cut = int(span * p)
        if yes:
            span = cut
        else:
            low, span = low + cut, span - cut
        odds[key] = p + (yes - p) / seen, min(seen + 1, 400)
        return yes

    for k, row in enumerate(rows):
        for v in row:
            size, n = abs(v), 0
            while bit((k, n), size > n) and n < 9:
                n += 1
            if n > 8:
                rest = size - 8
                for i in range(rest.bit_length()):
                    if i < 40:
                        bit((k, 'long', i), i + 1 < rest.bit_length())
                for i in reversed(range(rest.bit_length() - 1)):
                    bit('low', rest >> i & 1)
            if size:
                bit((k, 'sign'), v < 0)
    digits = []
    for _ in range(count):
        low, d = divmod(low, 94)
        digits.append(chr(33 + d + (d > 0)))
    text = ''.join(reversed(digits)).rstrip('!')
    return text
