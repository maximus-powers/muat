"""Narration speech for the film: text handling, the Orpheus speech model on CPU, and
the round-trip check that each spoken line matches its script.

Nothing here imports Manim, so the speech step and the scenes can both use it. The
heavy imports sit inside the functions that need them.
"""
import ast
import hashlib
import re
from difflib import SequenceMatcher

SAMPLE_RATE = 48_000
MODEL_RATE = 24_000
# How a line is recorded. Change RECIPE with any of these, so that recordings made
# another way are not reused.
RECIPE = "3"
TEMPERATURE = 0.45     # sampling temperature: lower keeps pitch and speed steadier
TAKES = 8              # readings tried for one piece
PACE = 14.7            # letters per second of speech: the mean of the voice's first readings
PACE_BAND = 0.07       # a reading this close to PACE, as a share of it, is kept at once
LONGEST_PAUSE = 0.55   # seconds: a longer pause inside a piece is shortened to this
SENTENCE_GAP = 0.42    # seconds of quiet joined in after a sentence
CLAUSE_GAP = 0.25      # and after a clause, where a long sentence was split

# Spellings for speech, per speech model: (pattern, replacement). The captions keep
# the original text. Orpheus reads digits unreliably and needs some names spelled the
# way they sound.
KOKORO_SAY: list[tuple[str, str]] = [(r"\bReLU\b", "[ReLU](/ɹˈɛlu/)")]
ORPHEUS_SAY: list[tuple[str, str]] = [
    (r"\b1989\b", "nineteen eighty-nine"),
    (r"\b1854\b", "eighteen fifty-four"),
    (r"\b1954\b", "nineteen fifty-four"),
    (r"\b1973\b", "nineteen seventy-three"),
    (r"\bYoneda\b", "Yo-neh-da"),
    (r"\bLawvere\b", "Law-veer"),
    (r"\bCybenko\b", "Cy-benko"),
    # Written as acronyms, these two come out garbled. Written like this they are read
    # as two syllables each, most of the time with the sounds listed in SOUNDS.
    (r"\bSiLU\b", "Sill-oo"),
    (r"\bGELU\b", "Jell-oo"),
    # Written in three parts, so that the letter in the middle is said.
    (r"\bDeepONet\b", "Deep-O-Net"),
]
# How Whisper writes a name it does not know when the name is said correctly, and
# two spellings that are the same word.
HEARD_AS = {"lavere": "lawvere", "laavere": "lawvere", "sibenko": "cybenko",
            "cibenko": "cybenko", "sybenko": "cybenko", "hornick": "hornik",
            "kaylee": "cayley",
            "afterwards": "afterward", "towards": "toward", "analog": "analogue"}
# Yoneda as Whisper hears it: one word or three, with any of several vowels, and run
# together with the word that follows. Then SiLU and GELU, which it writes in one
# piece or two, with a c, a j or a doubled l.
HEARD_LIKE: list[tuple[str, str]] = [
    (r"\byona\s+dilemma\b", "yoneda lemma"),
    (r"\byo[\s-]*n[aeiouy]{1,2}h?[\s-]*d[aeiou]h?(?=(?:'?s)?\b)", "yoneda"),
    (r"\b[sc]ill?[\s-]*(?:oo|u)\b", "silu"),
    (r"\b[jg]ell?[\s-]*(?:oo|u)\b", "gelu"),
]
# Words the voice says in more than one way from one reading to the next, and the
# sounds a reading of each must have: phonemes as the recognizer of `Phones` writes
# them, without the spaces. Whisper cannot tell these readings apart, because it writes
# a name the way it expects to see it spelled.
SOUNDS: dict[str, str] = {"SiLU": "sɪluː", "GELU": "dʒɛluː", "Cybenko": "saɪb"}


def is_kokoro(voice: str) -> bool:
    return voice[:3] in ("am_", "bm_")


def spoken(text: str, voice: str) -> str:
    """The text handed to the speech model for `voice`."""
    for pattern, replacement in KOKORO_SAY if is_kokoro(voice) else ORPHEUS_SAY:
        text = re.sub(pattern, replacement, text)
    return text


def cache_key(text: str, voice: str, speed: float = 1.0) -> str:
    """Name of the cached recording of one narration line."""
    said = f"{voice}|{speed}|{RECIPE}|{spoken(text, voice)}"
    return hashlib.sha1(said.encode()).hexdigest()[:20]


def listed(script: str) -> list[str]:
    """The words of `script` whose sounds are checked."""
    return [word for word in SOUNDS if re.search(rf"\b{word}\b", script)]


def unheard(script: str, phones: str) -> list[str]:
    """The listed words of `script` whose sounds are missing from a phoneme transcript."""
    run = phones.replace(" ", "")
    return [word for word in listed(script) if SOUNDS[word] not in run]


SPOKEN_BY = ("voice", "enter_section", "next_subsection")


def narration(source: str) -> list[str]:
    """Every line a scene file has spoken, in source order: the first argument of
    `voice(...)` and of the two section openers, which speak the line they are given."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in SPOKEN_BY and node.args):
            arg = node.args[0]
            if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
                raise ValueError(f"line {node.lineno}: narration must be a string literal")
            if arg.value:
                found.append((node.lineno, node.col_offset, arg.value))
    return [text for _, _, text in sorted(found)]


def _halves(sentence: str, most: int) -> list[str]:
    """A sentence of more than `most` words, split at the clause mark nearest its
    middle; each half is split again while it is still too long."""
    count = len(sentence.split())
    if count <= most:
        return [sentence]
    marks = [m.end() for m in re.finditer(r"[,;:]\s", sentence)]
    sizes = [(abs(len(sentence[:m].split()) - count / 2), m) for m in marks
             if 6 <= len(sentence[:m].split()) <= count - 6]
    if not sizes:
        return [sentence]
    cut = min(sizes)[1]
    return [*_halves(sentence[:cut].strip(), most), *_halves(sentence[cut:].strip(), most)]


def chunks(text: str, limit: int = 26, most: int = 34, least: int = 6) -> list[str]:
    """Split a line into pieces of about `limit` words, each read on its own.

    Pieces end at sentence ends. A sentence of more than `most` words is split at a
    clause mark, and a last piece of fewer than `least` words joins the piece before
    it, so that no stub of a few words is read alone."""
    sentences = [half for sentence in re.split(r"(?<=[.?!])\s+", text.strip())
                 for half in _halves(sentence, most)]
    pieces, current = [], ""
    for sentence in sentences:
        joined = f"{current} {sentence}".strip()
        whole = not current or current[-1] in ".?!"
        if current and (len(joined.split()) > limit or not whole):
            pieces.append(current)
            current = sentence
        else:
            current = joined
    if current:
        pieces.append(current)
    if (len(pieces) > 1 and len(pieces[-1].split()) < least and pieces[-2][-1] in ".?!"
            and len(f"{pieces[-2]} {pieces[-1]}".split()) <= most):
        pieces[-2:] = [f"{pieces[-2]} {pieces[-1]}"]
    return pieces


_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen")
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _number(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10 - 2] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _number(n % 100))
    return _number(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + _number(n % 1000))


def _year(n: int) -> str:
    if n % 100 == 0 or 2000 <= n < 2010:
        return _number(n)
    return _number(n // 100) + " " + ("o " if n % 100 < 10 else "") + _number(n % 100)


def words(text: str) -> list[str]:
    """Lower-case words with numbers spelled out, for comparing script and transcript."""
    text = text.lower()
    for pattern, replacement in HEARD_LIKE:
        text = re.sub(pattern, replacement, text)
    # "4.1" is said "four point one", and "m-1" is said "m minus one".
    text = re.sub(r"(\d)\.(\d)", r"\1 point \2", text)
    text = re.sub(r"(?<=[a-z0-9])-(?=\d)", " minus ", text)
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text.replace("-", " ").replace("%", " percent"))
    out: list[str] = []
    for token in re.findall(r"[a-z']+|\d+", text):
        if token.isdigit():
            n = int(token)
            out += (_year(n) if 1100 <= n <= 2099 else _number(n)).split()
        elif token.strip("'"):
            word = token.replace("'", "")
            out.append(HEARD_AS.get(word, word))
    # "one hundred and five" and "105" are the same number.
    return [w for i, w in enumerate(out) if not (w == "and" and i and out[i - 1] == "hundred")]


def compare(script: str, heard: str) -> tuple[float, list[str]]:
    """Match ratio of two texts and the places where they differ. Word breaks are
    ignored when nothing else differs, so "two L h" and "2LH" count as equal."""
    a, b = words(script), words(heard)
    if "".join(a) == "".join(b):
        return 1.0, []
    match = SequenceMatcher(None, a, b, autojunk=False)
    diffs = [f"{' '.join(a[i:j]) or '-'} > {' '.join(b[k:m]) or '-'}"
             for op, i, j, k, m in match.get_opcodes() if op != "equal"]
    return round(match.ratio(), 4), diffs


def _plain(token: str) -> str:
    return re.sub(r"[^a-z0-9]", "", token.lower())


def word_times(text: str, seconds: float,
               pieces: list[tuple[str, float]] | None = None) -> list[tuple[str, float]]:
    """Each written word of a line, in lower case without punctuation, with the second
    at which it is spoken.

    `pieces` holds the text and length of each piece the line was recorded in. A piece
    begins where the recording puts it, and its words share its length by their spoken
    letters, with room for the pause after a clause or a sentence. Without `pieces`
    the whole line is spread that way, which is how a silent preview is timed."""
    out: list[tuple[str, float]] = []
    start = 0.0
    for piece, length in pieces or [(text, seconds)]:
        tokens = [t for t in piece.split() if _plain(t)]
        shares = [len("".join(words(t))) + 1.0
                  + (6.0 if t[-1] in ".?!:" else 3.0 if t[-1] in ",;" else 0.0)
                  for t in tokens[:-1]]
        shares.append(len("".join(words(tokens[-1]))) + 1.0)
        run, total = 0.0, sum(shares)
        for token, share in zip(tokens, shares, strict=True):
            out.append((_plain(token), start + length * run / total))
            run += share
        start += length + (SENTENCE_GAP if piece[-1] in ".?!" else CLAUSE_GAP)
    return out


def find_cue(times: list[tuple[str, float]], cue: str, begin: int = 0) -> int:
    """Index of the first word of `cue` in `times`, at or after `begin`; -1 if the
    words of the cue do not come up there."""
    want = [_plain(t) for t in cue.split() if _plain(t)]
    have = [word for word, _ in times]
    for i in range(begin, len(have) - len(want) + 1):
        if want and have[i:i + len(want)] == want:
            return i
    return -1


def cue_errors(source: str) -> list[str]:
    """The word cues of a scene file that their line does not hold, in order. A cue is
    the string handed to `until` inside a `with self.voice(...) as v:` block."""
    errors = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.With):
            continue
        call = node.items[0].context_expr
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "voice" and call.args
                and isinstance(call.args[0], ast.Constant)):
            continue
        text = call.args[0].value
        times, begin = word_times(text, 1.0), 0
        cues = sorted((c.lineno, c.col_offset, c.args[0].value) for c in ast.walk(node)
                      if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                      and c.func.attr == "until" and c.args
                      and isinstance(c.args[0], ast.Constant)
                      and isinstance(c.args[0].value, str))
        for line, _, cue in cues:
            found = find_cue(times, cue, begin)
            if found < 0:
                errors.append(f"line {line}: cue {cue!r} is not in the rest of: {text[:60]}")
            else:
                begin = found
    return errors


def trim(pcm, rate: int, pad: float = 0.05):
    """Drop leading and trailing near-silence, keeping a short pad."""
    import numpy as np

    level = np.abs(pcm)
    loud = np.flatnonzero(level > 0.02 * float(level.max() or 1.0))
    if loud.size == 0:
        return pcm
    lo = max(0, int(loud[0]) - int(pad * rate))
    hi = min(len(pcm), int(loud[-1]) + int(pad * rate))
    return pcm[lo:hi]


def level(pcm, target_db: float = -20.0, peak: float = 0.95):
    """Scale to a common loudness, measured on the frames that carry speech."""
    import numpy as np

    frame = 1024
    usable = len(pcm) // frame * frame
    if usable == 0:
        return pcm
    rms = np.sqrt(np.mean(pcm[:usable].reshape(-1, frame) ** 2, axis=1))
    active = rms[rms > 0.05 * float(rms.max() or 1.0)]
    gain = 10 ** (target_db / 20) / float(np.sqrt(np.mean(active ** 2)) or 1.0)
    return pcm * min(gain, peak / float(np.abs(pcm).max() or 1.0))


def pauses(pcm, rate: int, least: float = 0.15) -> list[float]:
    """Lengths in seconds of the quiet stretches of at least `least` seconds."""
    import numpy as np

    frame = rate // 50
    usable = len(pcm) // frame * frame
    if usable == 0:
        return []
    rms = np.sqrt(np.mean(pcm[:usable].reshape(-1, frame) ** 2, axis=1))
    quiet = np.concatenate([[False], rms < 0.06 * float(np.percentile(rms, 95) or 1.0),
                            [False]])
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8)))
    runs = (edges[1::2] - edges[0::2]) * frame / rate
    return [round(float(r), 2) for r in runs if r >= least]


def tightened(pcm, rate: int, most: float = LONGEST_PAUSE):
    """The samples with every quiet stretch longer than `most` seconds cut down to
    `most`. The cut is made in the middle of the quiet, with a short fade on each side."""
    import numpy as np

    frame = rate // 50
    usable = len(pcm) // frame * frame
    if usable == 0:
        return pcm
    rms = np.sqrt(np.mean(pcm[:usable].reshape(-1, frame) ** 2, axis=1))
    quiet = np.concatenate([[False], rms < 0.06 * float(np.percentile(rms, 95) or 1.0),
                            [False]])
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8)))
    keep, at = [], 0
    for lo, hi in zip(edges[0::2] * frame, edges[1::2] * frame, strict=True):
        extra = (hi - lo) - int(most * rate)
        if extra <= 0 or lo == 0 or hi >= usable:
            continue
        cut = lo + (hi - lo - extra) // 2
        keep.append(faded(pcm[at:cut], rate, 0.005))
        at = cut + extra
    keep.append(faded(pcm[at:], rate, 0.005) if keep else pcm)
    return np.concatenate(keep)


def pace(script: str, pcm, rate: int) -> float:
    """Letters spoken per second, not counting the pauses."""
    speaking = len(pcm) / rate - sum(pauses(pcm, rate))
    return len("".join(words(script))) / max(speaking, 0.1)


def faded(pcm, rate: int, ramp: float = 0.01):
    """The samples with a short ramp up at the start and down at the end."""
    import numpy as np

    n = min(int(ramp * rate), len(pcm) // 2)
    out = pcm.copy()
    if n:
        out[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
        out[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return out


class Orpheus:
    """The Orpheus speech model, run on CPU by llama.cpp, with its SNAC audio decoder.

    Orpheus is a language model that writes audio tokens, seven per frame of sound.
    The token numbers below are fixed by the published checkpoint. `model_path` is
    the checkpoint in llama.cpp format and `codec` names the SNAC decoder."""

    START_HUMAN, BOS, EOT, END_HUMAN, START_AI = 128259, 128000, 128009, 128260, 128261
    START_SPEECH, END_SPEECH, AUDIO0 = 128257, 128258, 128266
    LIMIT = 1700  # audio tokens; about 20 seconds

    def __init__(self, model_path: str, codec: str, threads: int = 16):
        from llama_cpp import Llama
        from snac import SNAC

        self.llm = Llama(model_path=model_path, n_ctx=4096, n_threads=threads,
                         n_threads_batch=threads, verbose=False)
        self.codec = SNAC.from_pretrained(codec).eval()

    def take(self, text: str, voice: str, seed: int):
        """One reading of `text` as 24 kHz mono samples, or None when the model ran to
        the token limit without finishing."""
        import numpy as np
        import torch

        said = self.llm.tokenize(f"{voice}: {text}".encode(), add_bos=False, special=False)
        prompt = [self.START_HUMAN, self.BOS, *said, self.EOT, self.END_HUMAN,
                  self.START_AI, self.START_SPEECH]
        self.llm.set_seed(seed)
        got: list[int] = []
        for token in self.llm.generate(prompt, top_k=40, top_p=0.9, temp=TEMPERATURE,
                                       repeat_penalty=1.1, reset=True):
            if token == self.END_SPEECH:
                break
            got.append(token)
            if len(got) >= self.LIMIT:
                return None
        codes = [t - self.AUDIO0 for t in got if t >= self.AUDIO0]
        coarse, mid, fine = [], [], []
        for i in range(len(codes) // 7):
            frame = [codes[7 * i + k] - 4096 * k for k in range(7)]
            if any(v < 0 or v >= 4096 for v in frame):
                continue
            coarse.append(frame[0])
            mid += [frame[1], frame[4]]
            fine += [frame[2], frame[3], frame[5], frame[6]]
        if not coarse:
            return None
        with torch.inference_mode():
            audio = self.codec.decode([torch.tensor(x)[None] for x in (coarse, mid, fine)])
        return audio.squeeze().numpy().astype(np.float32)


class Listener:
    """Whisper, used to check that a reading says what the script says."""

    def __init__(self, size: str = "small.en"):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(size, device="cpu", compute_type="int8")

    def hear(self, pcm, rate: int) -> str:
        from scipy.signal import resample_poly

        wide = resample_poly(pcm, 16_000, rate).astype("float32")
        segments, _ = self.model.transcribe(wide, language="en", beam_size=5)
        return " ".join(s.text.strip() for s in segments)


class Phones:
    """A phoneme recognizer, used to check how a word listed in SOUNDS was said. The
    model is loaded when the first such word comes up."""

    def __init__(self, name: str):
        self.name, self.loaded = name, None

    def hear(self, pcm, rate: int) -> str:
        import torch
        from scipy.signal import resample_poly
        from transformers import AutoModelForCTC, AutoProcessor

        if self.loaded is None:
            self.loaded = (AutoProcessor.from_pretrained(self.name),
                           AutoModelForCTC.from_pretrained(self.name).eval())
        processor, model = self.loaded
        wide = resample_poly(pcm, 16_000, rate).astype("float32")
        values = processor(wide, sampling_rate=16_000, return_tensors="pt").input_values
        with torch.inference_mode():
            ids = model(values).logits.argmax(-1)
        return processor.batch_decode(ids)[0]


def read_line(engine: Orpheus, listener: Listener, text: str, voice: str,
              takes: int = TAKES, phones: Phones | None = None) -> tuple:
    """Speak one narration line piece by piece.

    A piece is read until Whisper hears the script word for word at a pace within
    PACE_BAND of PACE, up to `takes` readings. With `phones`, a piece that contains a
    word listed in SOUNDS must also have that word's sounds. Otherwise the reading kept
    is the one closest to the script, then one with the listed sounds, then the one
    closest to PACE. Each piece is brought to the same loudness before the pieces are
    joined.

    Returns (48 kHz samples, report). The report lists every piece with the reading
    kept, its pace, what was heard, where it differs from the script and the listed
    words whose sounds were not heard."""
    import numpy as np
    from scipy.signal import resample_poly

    parts, report = [], []
    for n, script in enumerate(chunks(text)):
        piece = spoken(script, voice)
        best, first, read = None, None, 0
        for attempt in range(takes):
            seed = int(hashlib.sha1(f"{voice}|{piece}|{attempt}".encode()).hexdigest()[:8], 16)
            pcm = engine.take(piece, voice, seed % 2_000_000_000)
            if pcm is None:
                continue
            read += 1
            pcm = tightened(trim(pcm, MODEL_RATE), MODEL_RATE)
            heard = listener.hear(pcm, MODEL_RATE)
            ratio, diffs = compare(script, heard)
            said = phones.hear(pcm, MODEL_RATE) if phones and listed(script) else ""
            wrong = unheard(script, said) if said else []
            speed = pace(piece, pcm, MODEL_RATE)
            off = abs(speed / PACE - 1)
            first = speed if first is None else first
            rank = (ratio, not wrong, -off)
            if best is None or rank > (best["match"], not best["sounds"], -best["off"]):
                best = {"piece": n, "text": script, "take": attempt, "match": ratio,
                        "heard": heard, "diffs": diffs, "sounds": wrong, "phones": said,
                        "pace": round(speed, 2), "off": off,
                        "seconds": round(len(pcm) / MODEL_RATE, 2),
                        "pauses": pauses(pcm, MODEL_RATE), "pcm": pcm}
            if ratio == 1.0 and off <= PACE_BAND and not wrong:
                break
        if best is None:
            raise RuntimeError(f"no usable reading of: {piece}")
        parts.append(faded(level(best.pop("pcm")), MODEL_RATE))
        best.update(off=round(best["off"], 3), first_pace=round(first, 2), readings=read)
        report.append(best)
    joined = parts[0]
    for before, part in zip(report, parts[1:], strict=False):
        gap = SENTENCE_GAP if before["text"][-1] in ".?!" else CLAUSE_GAP
        joined = np.concatenate([joined, np.zeros(int(gap * MODEL_RATE), np.float32), part])
    return resample_poly(joined, 2, 1).astype(np.float32), report
