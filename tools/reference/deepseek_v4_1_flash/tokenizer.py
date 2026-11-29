"""Reference byte-level BPE tokenizer of DeepSeek-V4.1-Flash, built from the GGUF vocabulary.

The vocabulary (129,280 tokens), the merge list (127,741) and the token types come from the GGUF
metadata (`tokenizer.ggml.*`); the `joyai-llm` pre-tokenizer is the Split sequence of the base
`tokenizer.json` (revision 08c8657f): three regex splits with isolated matches, then the GPT-2
byte-to-unicode map. Encoding first splits out every control (type 3) and user-defined (type 4)
token by leftmost-longest match on the raw text, as HF `tokenizers` matches added tokens with
`parse_special`; there is no normalizer and no automatic BOS. Each remaining piece is
pre-tokenized and merged by rank. It is a diagnostic oracle, cross-checked against HF `tokenizers`
on `tokenizer.json`; it needs the `regex` package for the Unicode classes.
"""

from functools import lru_cache

import regex

# The joyai-llm Split patterns of tokenizer.json, in order, each with behavior "Isolated".
PRETOKENIZE_PATTERNS = (
    r"\p{N}{1,3}",
    # CJK unified ideographs U+4E00-U+9FA5, hiragana U+3040-U+309F, katakana U+30A0-U+30FF.
    r"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    (
        r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
        r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
)

TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_USER_DEFINED = 4

BOS_ID = 0
EOS_ID = 1


def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte-level alphabet: printable Latin-1 bytes map to themselves, the other 68
    bytes to U+0100 upward in byte order."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    mapping = {b: chr(b) for b in keep}
    extra = 0
    for b in range(256):
        if b not in mapping:
            mapping[b] = chr(256 + extra)
            extra += 1
    return mapping


class Tokenizer:
    def __init__(self, tokens, merges, token_types):
        self.tokens = list(tokens)
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        if len(self.ids) != len(self.tokens):
            raise ValueError("duplicate token strings in the vocabulary")
        self.ranks = {}
        for rank, merge in enumerate(merges):
            left, right = merge.split(" ")
            self.ranks[(left, right)] = rank
        types = [int(t) for t in token_types]
        self.added = {
            self.tokens[i]: i
            for i, t in enumerate(types)
            if t in (TOKEN_TYPE_CONTROL, TOKEN_TYPE_USER_DEFINED)
        }
        ordered = sorted(self.added, key=len, reverse=True)
        # Alternation is leftmost-first; ordering by length makes it leftmost-longest.
        self._added_re = regex.compile("|".join(regex.escape(t) for t in ordered))
        self._splits = [regex.compile(p) for p in PRETOKENIZE_PATTERNS]
        self._byte_map = bytes_to_unicode()
        self._unbyte = {v: k for k, v in self._byte_map.items()}
        self._bpe = lru_cache(maxsize=1 << 20)(self._bpe_uncached)

    @classmethod
    def from_gguf_metadata(cls, meta) -> "Tokenizer":
        if meta["tokenizer.ggml.model"] != "gpt2" or meta["tokenizer.ggml.pre"] != "joyai-llm":
            raise ValueError("not the DeepSeek-V4.1 byte-level BPE tokenizer")
        return cls(
            meta["tokenizer.ggml.tokens"],
            meta["tokenizer.ggml.merges"],
            meta["tokenizer.ggml.token_type"],
        )

    def _pretokenize(self, text: str) -> list[str]:
        pieces = [text]
        for pattern in self._splits:
            out = []
            for piece in pieces:
                pos = 0
                for m in pattern.finditer(piece):
                    if m.start() > pos:
                        out.append(piece[pos : m.start()])
                    if m.end() > m.start():
                        out.append(m.group())
                    pos = m.end()
                if pos < len(piece):
                    out.append(piece[pos:])
            pieces = out
        return pieces

    def _bpe_uncached(self, word: str) -> tuple[int, ...]:
        parts = list(word)
        while len(parts) > 1:
            best = None
            for i in range(len(parts) - 1):
                rank = self.ranks.get((parts[i], parts[i + 1]))
                if rank is not None and (best is None or rank < best[0]):
                    best = (rank, i)
            if best is None:
                break
            pair = (parts[best[1]], parts[best[1] + 1])
            merged, i = [], 0
            while i < len(parts):
                if i < len(parts) - 1 and (parts[i], parts[i + 1]) == pair:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        return tuple(self.ids[p] for p in parts)

    def encode(self, text: str, literal_spans=()) -> list[int]:
        """Token ids of `text`, with special and user-defined tokens recognised in the text except
        within `literal_spans`, sorted disjoint (begin, end) character ranges of client-supplied
        text: an added token never starts inside a span or extends into one. Pre-tokenization
        still runs over each whole run between added tokens."""
        spans = list(literal_spans)
        previous_end = 0
        for begin, end in spans:
            if begin >= end or end > len(text) or begin < previous_end:
                raise ValueError("literal spans must be sorted, disjoint, nonempty and in range")
            previous_end = end
        ids: list[int] = []
        plain = 0
        i = 0
        span = 0
        while i < len(text):
            while span < len(spans) and spans[span][1] <= i:
                span += 1
            limit = len(text)
            if span < len(spans):
                if spans[span][0] <= i:
                    i = spans[span][1]
                    continue
                limit = spans[span][0]
            # The alternation is ordered longest first, so match() is the longest token at i.
            m = self._added_re.match(text, i, limit)
            if m is None:
                i += 1
                continue
            if i > plain:
                ids.extend(self._encode_plain(text[plain:i]))
            ids.append(self.added[m.group()])
            plain = i = m.end()
        if plain < len(text):
            ids.extend(self._encode_plain(text[plain:]))
        return ids

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in self._pretokenize(text):
            word = "".join(self._byte_map[b] for b in piece.encode("utf-8"))
            ids.extend(self._bpe(word))
        return ids

    def decode(self, ids) -> str:
        """Text of `ids`; added tokens are rendered as their literal strings."""
        out = bytearray()
        for i in ids:
            token = self.tokens[i]
            if token in self.added:
                out.extend(token.encode("utf-8"))
            else:
                out.extend(self._unbyte[c] for c in token)
        return out.decode("utf-8", errors="replace")
