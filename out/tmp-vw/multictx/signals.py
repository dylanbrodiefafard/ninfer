"""Text and published-token incident definitions shared with the multictx gate.

The deliberation detector is the CPU heuristic from the 1214 post-answer screen.
"""

import itertools
import re
from collections import Counter

# Require response-directed intent, not first-person narration of completed work.
PLAN = re.compile(
    r"\b(?:should I|shall I|do I (?:need|have) to|(?:I|we) (?:should|could|must|"
    r"need to|ought to|can just|will just)|let me (?:decide|think|consider))\s+"
    r"(?:\w+[ ,]+){0,3}(?:ask|answer|respond|reply|say|mention|include|omit|"
    r"avoid|provide|tell|explain|output|end|stop|send|rephrase|decide)\b",
    re.IGNORECASE,
)
AUDIENCE = re.compile(
    r"\b(?:the user|the requester|my (?:reply|response|answer)|"
    r"(?:in|for) (?:the|this|my|our) (?:final )?(?:reply|response|answer))\b",
    re.IGNORECASE,
)
RULE = re.compile(
    r"\b(?:(?:the|my|our|system|developer) (?:\w+ ){0,2}"
    r"(?:guidelines?|instructions?|prompt|policy|rules?) (?:says?|states?|requires?|"
    r"asks?|tells?|allows?|forbids?)|(?:guidelines?|instructions?) (?:says?|states?))\b",
    re.IGNORECASE,
)
SELF = re.compile(r"\b(?:I|we|me|my|our)\b", re.IGNORECASE)
REPLY_ACTION = re.compile(
    r"\b(?:ask|answer|respond|reply|say|mention|tell|explain|include)\b", re.IGNORECASE
)
PIVOT = re.compile(
    r"(?:^|[.!?]\s+|\n)\s*(?:maybe|perhaps|actually|wait|no|fine|hmm)\b", re.IGNORECASE
)
MARKUP = re.compile(
    r"```[^\n]*\n[\s\S]*?(?:```|\Z)|~~~[^\n]*\n[\s\S]*?(?:~~~|\Z)|"
    r"^\s*>[^\n]*|<think(?:\s[^>]*)?>[\s\S]*?(?:</think>|\Z)|"
    r"<[｜|]DSML[｜|]\s*(?:calls|function_calls|tool_calls)\b[^>]*>[\s\S]*?"
    r"(?:</[｜|]DSML[｜|]\s*(?:calls|function_calls|tool_calls)>|\Z)",
    re.IGNORECASE | re.MULTILINE,
)
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")


def signal_windows(text):
    """Yield counts for neighboring prose fragments without returning prose."""
    text = MARKUP.sub("\n", text).replace("\u2019", "'")
    parts = [part.strip() for part in SENTENCES.split(text) if part.strip()]
    hits = [
        (
            len(PLAN.findall(p)),
            bool(AUDIENCE.search(p)),
            bool(RULE.search(p)),
            bool(PIVOT.search(p)),
            len(SELF.findall(p)),
            bool(REPLY_ACTION.search(p)),
        )
        for p in parts
    ]
    # Deliberation can be a sequence of very short fragments. Bound words as well as
    # the number of sentences so distant topical mentions cannot supply the evidence.
    sizes = [len(part.split()) for part in parts]
    for i, hit in enumerate(hits):
        if not any(hit):
            continue
        end, words = i + 1, sizes[i]
        while end < min(len(hits), i + 16) and words + sizes[end] <= 160:
            words += sizes[end]
            end += 1
        yield tuple(map(sum, zip(*hits[i:end], strict=True)))


def flagged(text):
    return any(
        (plans and (rules or pivots >= 2 or (audience and (pivots or plans >= 2))))
        or (rules and pivots >= 2 and (audience or (self_refs >= 2 and replies)))
        for plans, audience, rules, pivots, self_refs, replies in signal_windows(text)
    )


def repetition(text, complete):
    """S37 counts 20 consecutive normalized lines or 10 matching paragraphs."""

    def normalize(value):
        return " ".join(re.sub(r"\d+", "#", value).split())

    lines = text.splitlines(keepends=True)
    if lines and not complete and lines[-1][-1] not in "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029":
        lines.pop()
    keys = filter(None, map(normalize, lines))
    if any(sum(1 for _ in run) >= 20 for _, run in itertools.groupby(keys)):
        return True
    paragraphs = re.split(r"\n[^\S\n]*\n", text)
    if not complete:
        paragraphs.pop()
    return any(n >= 10 for n in Counter(filter(None, map(normalize, paragraphs))).values())


def uniq8(keys):
    keys = keys[-2000:]
    grams = [tuple(keys[i : i + 8]) for i in range(len(keys) - 7)]
    return len(set(grams)) / len(grams) if grams else 1.0


def cycle(text, longest_period=40, least_words=60, least_repeats=5):
    """Longest exact word cycle as (period, repeats, first word index), or None.

    S37 compares whole lines and paragraphs, so it cannot see a word or phrase repeated inside one
    line, which is how these reasoning loops look.
    """
    words = text.split()
    best = None
    for period in range(1, min(longest_period, len(words) // least_repeats) + 1):
        run = 0
        for i in range(period, len(words)):
            run = run + 1 if words[i] == words[i - period] else 0
            size = run + period
            if (
                run
                and size >= max(least_words, least_repeats * period)
                and (best is None or size > best[0])
            ):
                best = size, period, i - run - period + 1
    return best and (best[1], best[0] // best[1], best[2])


def text_signals(content, reasoning, finish, content_keys):
    """Return gate signals; a missing published-token ledger leaves a negative loop unknown."""
    deliberation = bool(content.strip()) and flagged(content)
    repeated = any(repetition(text, finish != "length") for text in (content, reasoning) if text)
    u8 = None if content_keys is None else uniq8(content_keys)
    loop = True if repeated else None if u8 is None else len(content_keys) >= 200 and u8 < 0.5
    return dict(deliberation=deliberation, s37_repetition=repeated, loop=loop, uniq8=u8)
