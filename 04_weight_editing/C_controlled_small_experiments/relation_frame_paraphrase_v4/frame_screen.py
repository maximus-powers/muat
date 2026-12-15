"""Check only abstract templates. No panel or model imports."""

import re

ENDINGS = (" looks", " appears", " seems", " stays", " remains")
EXACT = "The official color of {} is"
PARAPHRASES = ("{} uses the official color", "For {}, the designated color is")


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def trigrams(last_word: str, suffix: str) -> tuple[set, set]:
    # Keep every span containing at least one new letter. The word-final
    # characters followed only by a separator belong to the invariant stem.
    text = last_word + " " + normalize(suffix)
    chars = {text[i - 2 : i + 1] for i in range(len(last_word) + 1, len(text))}
    words = text.split()
    triples = set(zip(words, words[1:], words[2:]))
    return chars, triples


def screen(endings: tuple[str, ...] = ENDINGS) -> dict:
    normalized = [normalize(s) for s in endings]
    if (
        len(endings) != 5
        or len(set(normalized)) != 5
        or not all(s.startswith(" ") and s.strip() for s in endings)
        or "is" in normalized
    ):
        raise ValueError("Require five distinct new endings with a space boundary")
    held = [normalize(t.replace("{}", " ")) for t in PARAPHRASES]
    content = set(" ".join(held).split()) - {"for", "the", "is"}
    common = content.intersection(" ".join(normalized).split())
    shared_chars, shared_words = set(), set()
    # A shared boundary trigram must match for the same last letter, or
    # match an internal trigram for some possible last letter.
    for last in "abcdefghijklmnopqrstuvwxyz0123456789":
        word = "subject" + last
        for template in PARAPHRASES:
            before, after = template.split("{}")
            chars, words = trigrams(word, after)
            chars.update(trigrams("", before)[0])
            full = normalize(template.format(word)).split()
            words.update(zip(full, full[1:], full[2:]))
            for suffix in endings:
                c, w = trigrams(word, suffix)
                shared_chars.update(c & chars)
                shared_words.update(w & words)
    if common or shared_chars or shared_words:
        raise ValueError((sorted(common), sorted(shared_chars), sorted(shared_words)))
    scaffold = "the official color"
    assert scaffold in EXACT.lower() and scaffold in PARAPHRASES[0]
    return {
        "shared_scaffold": scaffold,
        "new_endings": list(endings),
        "screened_templates": list(PARAPHRASES),
        "new_shared_content": sorted(common),
        "new_shared_character_trigrams": sorted(shared_chars),
        "new_shared_word_trigrams": sorted(shared_words),
        "scope": "Case-folded alphanumeric words with single spaces. Include all trigrams crossing into new letters. Exclude spans confined to the unchanged stem and separator.",
    }
