"""Conservative decimal operand grammar for new protocols. V1 remains checkpoint-bound."""

import re

from cahokia.compute import MAX_I32, MIN_I32

VERSION = "signed-ascii-integers-v2"
INTEGER = re.compile(r"[+-]?[0-9]+")
# Signs belong to a literal, including their adjacency. Isolated signs or other
# numeric notation cannot be silently dropped. A comma and a space separate list items.
FORBIDDEN = re.compile(
    r"[%/\\$#^~|]|[0-9]\s+(?=[+-]?[0-9])|[0-9]\s*[:.]\s*[+-]?[0-9]|[0-9],[+-]?[0-9]"
    r"|[0-9]\s+,\s*[+-]?[0-9]|[0-9]\s+(?:to|through|percent)\b\s*[+-]?[0-9]*"
    r"|[0-9],\s+[0-9]{3}\b|\.[ \t]+[+-]?[0-9]", re.I)


def strict_literals(text):
    if not isinstance(text, str) or len(text) > 65536:
        raise ValueError("invalid input length")
    if not text.isascii() or FORBIDDEN.search(text):
        raise ValueError("unsupported numeric notation")
    values = []
    end = 0
    for match in INTEGER.finditer(text):
        i, j = match.span()
        gap = text[end:i]
        if ("+" in gap or "-" in gap or (i and text[i-1] not in " \n\t\r([=:")
                or (j < len(text) and text[j] not in " \n\t\r.,;?!)]")):
            raise ValueError("ambiguous numeric boundary")
        if j+1 < len(text) and text[j] in ".," and not text[j+1].isspace():
            raise ValueError("ambiguous punctuation")
        digits = match[0].lstrip("+-")
        if len(values) >= 32 or len(digits) > 10 or (len(digits) > 1 and digits[0] == "0"):
            raise ValueError("noncanonical decimal operand")
        value = int(match[0])
        if not MIN_I32 <= value <= MAX_I32:
            raise ValueError("integer out of range")
        values.append(value)
        end = j
    if "+" in text[end:] or "-" in text[end:]:
        raise ValueError("unattached sign")
    return tuple(values)
