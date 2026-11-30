"""Pure text helpers: word alignment for streaming, phrase joining, cleanup."""

from __future__ import annotations

import difflib
import re


def norm(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def remaining_words(committed: list[str], final: list[str]) -> list[str]:
    """Words of `final` that come after what was already typed from partials."""
    if not committed:
        return final
    a, b = [norm(w) for w in committed], [norm(w) for w in final]
    n = len(a)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if i1 <= n <= i2:
            j = j1 + (n - i1) if tag == "equal" else j2
            return final[j:]
    return []


def agreed_prefix(prev: list[str], cur: list[str]) -> list[str]:
    """Words both hypotheses agree on (ignoring case/punctuation), minus the newest word."""
    out = []
    for x, y in zip(prev, cur[:-1]):  # never commit the newest word; it may still be changing
        if norm(x) != norm(y):
            break
        # punctuation still flickering between decodes -> commit the bare word
        out.append(y if x == y else re.sub(r"[,.;:!?]+$", "", y))
    return out


def overlap(prev: list[str], new: list[str], max_words: int = 4) -> int:
    """How many leading words of `new` repeat the tail of `prev` (forced-split seam)."""
    for k in range(min(max_words, len(prev), len(new)), 0, -1):
        if [norm(w) for w in prev[-k:]] == [norm(w) for w in new[:k]]:
            return k
    return 0


def keep_capital(w: str) -> bool:
    return w == "I" or w.startswith("I'") or (len(w) > 1 and w.isupper())


def continue_casing(prev_text: str, words: list[str]) -> list[str]:
    """The model capitalises every chunk; after a mid-sentence pause that's wrong."""
    if (words and prev_text and prev_text.rstrip()[-1:] not in ".?!"
            and words[0][:1].isupper() and not keep_capital(words[0])):
        return [words[0][0].lower() + words[0][1:]] + words[1:]
    return words


def join(parts: list[str]) -> str:
    out = ""
    for p in parts:
        w = p.split()
        if not w:
            continue
        w = continue_casing(out, w)
        out = (out + " " if out else "") + " ".join(w)
    return out


_FILLER = re.compile(r"(?<![\w'])(?:u+m+|u+h+|uhm+|erm+|hmm+|mhm)(?![\w'])[,.]?\s*", re.I)
# Stutters on short function words ("a a a minimum" -> "a minimum"); real doubles like
# "had had" / "that that" are left alone.
_STUTTER = re.compile(r"\b(a|an|the|i|to|and|of|it|it's|is|in|so|we|you|my|but|like|i'm|that's)(?:[,\s]+\1\b)+", re.I)


# A restarted phrase: "why is the why is the overlay" -> "why is the overlay".
# Only an exact double with plain spaces; "testing one two" x5 or "thank you, thank you"
# are deliberate and kept.
_RESTART = re.compile(r"(?<![\w'])((?:[\w']+ ){1,3}[\w']+) \1(?![\w'])(?! \1(?![\w']))", re.I)


def _collapse_restarts(t: str) -> str:
    def sub(m: re.Match) -> str:
        before = t[:m.start()].rstrip()
        if before.lower().endswith(m.group(1).lower()):  # part of a longer run: keep it
            return m.group(0)
        return m.group(1)
    return _RESTART.sub(sub, t)


def clean(text: str) -> str:
    t = _FILLER.sub("", text)
    t = _collapse_restarts(t)
    t = _STUTTER.sub(lambda m: m.group(0).split()[0].rstrip(","), t)
    t = re.sub(r"\s+([,.?!])", r"\1", t)
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r"([.?!])\s*,", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    t = re.sub(r"^[,.\s]+", "", t)
    # re-capitalise sentence starts that lost their first word to a filler
    t = re.sub(r"(^|[.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
    return t
