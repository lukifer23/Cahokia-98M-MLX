"""Original-text, Unicode-aware occurrence indexing for the fixed signed-i32 ABI."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
import re
import unicodedata

from cahokia.compute import MIN_I32, MAX_I32
from cahokia.data.tokenizer import CONTROLS
from cahokia.iii.config import DIGITS

VERSION = "iv-integer-spans-1"
# The currency sign, if present, may follow or precede a single adjacent sign.
NUMBER = re.compile(r"(?P<prefix>[+−-]?\$?|\$[+−-])(?P<body>[0-9]+(?:,[0-9]+)*)")
DECIMAL = re.compile(r"(?:0|[1-9][0-9]*|[1-9][0-9]{0,2}(?:,[0-9]{3})+)\Z")
IDENTIFIER = re.compile(r"(?<![\w.])[^\W\d_][\w]*[0-9][\w]*(?!\w)")
MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DATE = re.compile(rf"\b(?:{MONTH}\.?\s+\d{{1,2}}|\d{{1,2}}\s+{MONTH})\b", re.I)
AMBIGUOUS = re.compile(
    r"\d\s+(?=[+−-]?\$?\d)|\d\s*[:/\\*×÷^–—−+-]\s*[$+−-]?\d|"
    r"\d\s*(?:%|‰|percent\b)|\d\s+,\s*\d|\d\s*[.]\s*\d|"
    r"[+−-]\s+[$+−-]?\d|[$]\s+[$+−-]?\d|[+−-]\s+\$|"
    r"\d[’']\d|\d\s*(?:through|until)\s+\d",
    re.I,
)
LEFT = "([{:;=,!?“‘\"'«‹「『【"
RIGHT = ")]}:;,.!?\"'”’»›」』】"
MAX_LENGTH = 65536


@dataclass(frozen=True, slots=True)
class Span:
    """Half-open codepoint and token offsets. One address per occurrence."""

    index: int
    start: int
    end: int
    value: int
    token_start: int | None = None
    token_end: int | None = None


@dataclass(frozen=True, slots=True)
class Extraction:
    status: str
    spans: tuple[Span, ...] = ()
    reason: str | None = None

    @property
    def values(self):
        return tuple(s.value for s in self.spans)


def unsupported(reason):
    # A partial operand list would renumber addresses after a rejected quantity.
    return Extraction("unsupported", reason=reason)


def extract(text):
    if not isinstance(text, str) or len(text) > MAX_LENGTH:
        raise ValueError("invalid prompt or length")
    if not text.isascii() and any(
        (c.isnumeric() and not c.isascii()) or unicodedata.category(c) == "Cf" for c in text
    ):
        return unsupported("noncanonical numeric glyph or hidden formatting")
    # Do not treat the final digit of an identifier in "Rose46: 193" as one
    # side of a time or ratio. All offsets and signs still refer to the original.
    quantities = IDENTIFIER.sub("ID", text)
    if DATE.search(quantities) or AMBIGUOUS.search(quantities):
        return unsupported("ambiguous expression or date")
    # Ignore a bare identifier such as A17 or R2D2. A number with an attached unit,
    # a hyphenated numeric range, version or exponent remains unsupported.
    identifiers = iter(IDENTIFIER.finditer(text))
    ident = next(identifiers, None)
    spans = []
    last = 0
    for match in NUMBER.finditer(text):
        i, j = match.span()
        while ident and ident.end() <= i:
            ident = next(identifiers, None)
        if ident and ident.start() <= i and j <= ident.end() and not match["prefix"]:
            continue
        if i and not (text[i - 1].isspace() or text[i - 1] in LEFT):
            return unsupported("left boundary")
        if j < len(text) and not (text[j].isspace() or text[j] in RIGHT):
            return unsupported("right boundary")
        if (
            j + 1 < len(text)
            and text[j] in ".,"
            and (text[j + 1].isalnum() or text[j + 1] in "$+-−")
        ):
            return unsupported("punctuation boundary")
        if re.search(r"[$+−]|(?<!\w)-(?!\w)|\d\s*[.]\s*$", text[last:i]):
            return unsupported("unattached operator or currency")
        body = match["body"]
        if len(body) > 13 or not DECIMAL.fullmatch(body):
            return unsupported("noncanonical grouping")
        value = int(body.replace(",", "")) * (-1 if set(match["prefix"]) & {"-", "−"} else 1)
        if not MIN_I32 <= value <= MAX_I32 or len(spans) >= 32:
            return unsupported("executor capacity")
        spans.append(Span(len(spans), i, j, value))
        last = j
    if re.search(r"[$+−]|(?<!\w)-(?!\w)", text[last:]):
        return unsupported("unattached operator or currency")
    return Extraction("ok" if spans else "empty", tuple(spans))


def align(text, encoding, *, offset=0):
    """Map spans to real ByteLevel offsets, including multibyte signs and quotes."""
    if type(offset) is not int or offset < 0:
        raise ValueError("invalid prompt prefix")
    ids = encoding.ids
    if any(i < len(CONTROLS) for i in ids):
        raise ValueError("control token inside user text")
    found = extract(text)
    if not found.spans:
        return found
    starts = [p for p, _ in encoding.offsets]
    ends = [q for _, q in encoding.offsets]
    out = []
    for s in found.spans:
        a = bisect_right(ends, s.start)
        b = bisect_left(starts, s.end)
        if not (
            0 <= a < b <= len(ids)
            and starts[a] == s.start
            and ends[b - 1] == s.end
            and all(s.start <= p < q <= s.end for p, q in encoding.offsets[a:b])
            and [i for i in ids[a:b] if i in DIGITS]
            == [DIGITS[int(c)] for c in text[s.start : s.end] if c.isdigit()]
        ):
            raise ValueError("token boundary differs from the span ABI")
        out.append(replace(s, token_start=offset + a, token_end=offset + b))
    return replace(found, spans=tuple(out))
