"""Engram n-gram hash of DeepSeek-V4.1-Flash: token ids to the 48 table rows of each position.

Written from the reference `inference/engram.py` (revision 08c8657f, `NgramHashState`,
`EngramLayout`, `compute_hash_multipliers`, `build_compressed_token_map`). It is an exact integer
oracle: production hashing must equal it bit for bit.

For position t and Engram layer index e (layers 1 and 14), let tok_s be the compressed id of the
token at t - s for s = 0..3, where a shift that reaches before the sequence start, and every longer
shift, uses the pad id token_map[2]. The rolling value is r_1 = tok_0 * m[e][0], then
r_n = r_{n-1} XOR tok_{n-1} * m[e][n-1]; every product is below 2^63 because each multiplier is
bounded by (2^63 - 1) / compressed_vocab, so the values are non-negative int64. For n-gram order
n = 2..4 and head h = 0..7 the row is (r_n mod p[e][n-2][h]) + offset[e][n-2][h], in the GGUF's
single concatenated table, column (n - 2) * 8 + h. Text only: no image (DEAD) tokens exist in this
identity's v1, so only the sequence start blocks a shift.
"""

from dataclasses import dataclass

import numpy as np

ENGRAM_LAYERS = (1, 14)
MAX_NGRAM = 4
HEADS_PER_NGRAM = 8
COLUMNS = (MAX_NGRAM - 1) * HEADS_PER_NGRAM  # 24 rows per position per Engram layer
ENGRAM_VOCAB = 16_000_000
COMPRESSED_VOCAB = 99_092
PAD_TOKEN_ID = 2
NUM_EMBEDDINGS = (384_006_168, 384_016_682)


@dataclass(frozen=True)
class EngramConstants:
    token_map: np.ndarray  # [129280] int64, raw id -> compressed id
    multipliers: np.ndarray  # [2, 4] int64
    primes: np.ndarray  # [2, 24] int64, column order (n - 2) * 8 + h
    offsets: np.ndarray  # [2, 24] int64, absolute rows of the concatenated table
    pad_id: int  # token_map[PAD_TOKEN_ID]

    @classmethod
    def from_gguf_metadata(cls, meta) -> "EngramConstants":
        token_map = np.asarray(meta["deepseek41.engram.token_map"], dtype=np.int64)
        multipliers = np.asarray(meta["deepseek41.ple.layer_multipliers"], dtype=np.int64).reshape(
            2, 4
        )
        primes = np.asarray(meta["deepseek41.ple.head_vocab_sizes"], dtype=np.int64).reshape(
            2, COLUMNS
        )
        offsets = np.asarray(meta["deepseek41.ple.head_offsets"], dtype=np.int64).reshape(
            2, COLUMNS
        )
        pad = int(meta["deepseek41.engram.pad_token_id"])
        return cls(token_map, multipliers, primes, offsets, int(token_map[pad]))


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24 (bases 2..41)."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    for p in small:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def derive_constants(token_map: np.ndarray) -> EngramConstants:
    """Recompute the multipliers, primes and offsets from the reference definitions.

    Primes: for each layer, n-gram order and head in order, the smallest unused prime above the
    previous one, starting each order's search at ENGRAM_VOCAB - 1. Offsets: per layer, the prefix
    sum of that layer's 24 primes, then shifted by the rows of the earlier layers (the GGUF
    concatenates both tables in layer order). Multipliers: 2 * default_rng(10007 * L).integers(0,
    bound, 4) + 1 with bound = ((2^63 - 1) // compressed_vocab) // 2.
    """
    vocab = int(token_map.max()) + 1
    if vocab != COMPRESSED_VOCAB:
        raise ValueError(f"compressed vocab {vocab}, expected {COMPRESSED_VOCAB}")
    seen: set[int] = set()
    primes = []
    for _ in ENGRAM_LAYERS:
        row = []
        for _ in range(MAX_NGRAM - 1):
            current = ENGRAM_VOCAB - 1
            for _ in range(HEADS_PER_NGRAM):
                candidate = current + 1
                while not _is_prime(candidate) or candidate in seen:
                    candidate += 1
                current = candidate
                seen.add(current)
                row.append(current)
        primes.append(row)
    primes_arr = np.array(primes, dtype=np.int64)
    offsets = np.zeros_like(primes_arr)
    base = 0
    for e in range(len(ENGRAM_LAYERS)):
        offsets[e] = base + np.concatenate([[0], np.cumsum(primes_arr[e, :-1])])
        base += NUM_EMBEDDINGS[e]
    bound = max(1, (np.iinfo(np.int64).max // vocab) // 2)
    mults = []
    for layer in ENGRAM_LAYERS:
        values = np.random.default_rng(10007 * layer).integers(
            0, bound, size=(MAX_NGRAM,), dtype=np.int64
        )
        mults.append(values * 2 + 1)
    return EngramConstants(
        token_map=np.asarray(token_map, dtype=np.int64),
        multipliers=np.array(mults, dtype=np.int64),
        primes=primes_arr,
        offsets=offsets,
        pad_id=int(token_map[PAD_TOKEN_ID]),
    )


def hash_rows(consts: EngramConstants, token_ids, history=()) -> np.ndarray:
    """Rows [T, 2, 24] (int64, absolute in the concatenated table) of positions len(history) ..
    len(history) + T - 1 of the sequence history + token_ids. `history` holds the raw ids of the
    earlier tokens (only the last 3 matter); an empty history means token_ids starts the
    sequence."""
    history = list(history)[-(MAX_NGRAM - 1) :]
    ids = np.asarray(list(history) + list(token_ids), dtype=np.int64)
    compressed = consts.token_map[ids]
    start = len(history)
    t = np.arange(start, ids.size)
    rows = np.empty((t.size, len(ENGRAM_LAYERS), COLUMNS), dtype=np.int64)
    tokens = []
    for shift in range(MAX_NGRAM):
        src = t - shift
        # history positions before the sequence start are absent: a shorter history than 3 tokens
        # means the sequence starts at index 0 of `ids`
        blocked = src < 0
        tokens.append(np.where(blocked, consts.pad_id, compressed[np.maximum(src, 0)]))
    tokens = np.stack(tokens, axis=-1)  # [T, 4]; a blocked shift implies every longer one is
    for e in range(len(ENGRAM_LAYERS)):
        products = tokens * consts.multipliers[e][None, :]
        rolling = products[:, 0]
        for n in range(1, MAX_NGRAM):
            rolling = np.bitwise_xor(rolling, products[:, n])
            cols = slice((n - 1) * HEADS_PER_NGRAM, n * HEADS_PER_NGRAM)
            rows[:, e, cols] = (
                rolling[:, None] % consts.primes[e, cols][None, :]
                + consts.offsets[e, cols][None, :]
            )
    return rows


def build_compressed_token_map(tokenizer_json) -> tuple[list[int], int]:
    """The reference `build_compressed_token_map` on the base `tokenizer.json`: tokens whose decoded
    text normalizes alike (NFKC, NFD, StripAccents, Lowercase, whitespace runs to one space, Strip,
    with a sentinel keeping a lone space) share one compressed id, in first-seen order; partial
    UTF-8 byte tokens are keyed by their raw token string. Needs the HF `tokenizers` package."""
    from tokenizers import Regex, Tokenizer, normalizers

    sentinel = ""
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = Tokenizer.from_file(str(tokenizer_json))
    key_to_new: dict[str, int] = {}
    size = backend.get_vocab_size(with_added_tokens=True)
    lookup = [0] * size
    for token_id in range(size):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "�" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized or text
        new_id = key_to_new.setdefault(key, len(key_to_new))
        lookup[token_id] = new_id
    return lookup, len(key_to_new)
