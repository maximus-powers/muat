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

# Spellings for speech, per speech model: (pattern, replacement). The captions keep
# the original text. Orpheus reads digits unreliably and needs two surnames spelled
# the way they sound.
KOKORO_SAY: list[tuple[str, str]] = [(r"\bReLU\b", "[ReLU](/ɹˈɛlu/)")]
ORPHEUS_SAY: list[tuple[str, str]] = [
    (r"\b1989\b", "nineteen eighty-nine"),
    (r"\b1854\b", "eighteen fifty-four"),
    (r"\b1954\b", "nineteen fifty-four"),
    (r"\b1973\b", "nineteen seventy-three"),
    (r"\bYoneda\b", "Yo-neh-da"),
    (r"\bLawvere\b", "Law-veer"),
]
# How Whisper writes a name it does not know when the name is said correctly.
HEARD_AS = {"yonada": "yoneda", "lavere": "lawvere", "laavere": "lawvere",
            "sibenko": "cybenko", "cibenko": "cybenko", "hornick": "hornik",
            "kaylee": "cayley"}


def is_kokoro(voice: str) -> bool:
    return voice[:3] in ("am_", "bm_")


def spoken(text: str, voice: str) -> str:
    """The text handed to the speech model for `voice`."""
    for pattern, replacement in KOKORO_SAY if is_kokoro(voice) else ORPHEUS_SAY:
        text = re.sub(pattern, replacement, text)
    return text


def cache_key(text: str, voice: str, speed: float = 1.0) -> str:
    """Name of the cached recording of one narration line."""
    return hashlib.sha1(f"{voice}|{speed}|{spoken(text, voice)}".encode()).hexdigest()[:20]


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


def chunks(text: str, limit: int = 26) -> list[str]:
    """Split a line at sentence ends into pieces of at most about `limit` words."""
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.?!])\s+", text.strip()):
        joined = f"{current} {sentence}".strip()
        if current and len(joined.split()) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = joined
    return [*pieces, current] if current else pieces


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
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text.lower().replace("-", " "))
    out: list[str] = []
    for token in re.findall(r"[a-z']+|\d+", text):
        if token.isdigit():
            n = int(token)
            out += (_year(n) if 1100 <= n <= 2099 else _number(n)).split()
        elif token.strip("'"):
            out.append(token.replace("'", ""))
    return out


def compare(script: str, heard: str) -> tuple[float, list[str]]:
    """Match ratio of two texts and the places where they differ. Word breaks are
    ignored when nothing else differs, so "two L h" and "2LH" count as equal."""
    a, b = words(script), [HEARD_AS.get(w, w) for w in words(heard)]
    if "".join(a) == "".join(b):
        return 1.0, []
    match = SequenceMatcher(None, a, b, autojunk=False)
    diffs = [f"{' '.join(a[i:j]) or '-'} > {' '.join(b[k:m]) or '-'}"
             for op, i, j, k, m in match.get_opcodes() if op != "equal"]
    return round(match.ratio(), 4), diffs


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
        for token in self.llm.generate(prompt, top_k=40, top_p=0.9, temp=0.6,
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


def read_line(engine: Orpheus, listener: Listener, text: str, voice: str,
              takes: int = 5) -> tuple:
    """Speak one narration line piece by piece. Each piece is read until Whisper hears
    the script word for word, up to `takes` readings, and the closest reading is kept.

    Returns (48 kHz samples, report). The report lists every piece with the reading
    kept, what was heard and where it differs from the script."""
    import numpy as np
    from scipy.signal import resample_poly

    parts, report = [], []
    for n, script in enumerate(chunks(text)):
        piece = spoken(script, voice)
        best = None
        for attempt in range(takes):
            seed = int(hashlib.sha1(f"{voice}|{piece}|{attempt}".encode()).hexdigest()[:8], 16)
            pcm = engine.take(piece, voice, seed % 2_000_000_000)
            if pcm is None:
                continue
            pcm = trim(pcm, MODEL_RATE)
            heard = listener.hear(pcm, MODEL_RATE)
            ratio, diffs = compare(script, heard)
            pace = len(piece.split()) / max(len(pcm) / MODEL_RATE, 0.1)
            if not 1.3 <= pace <= 4.5:   # words per second outside any natural reading
                ratio = min(ratio, 0.5)
                diffs = [*diffs, f"pace {pace:.1f} words per second"]
            if best is None or ratio > best["match"]:
                best = {"piece": n, "text": script, "take": attempt, "match": ratio,
                        "heard": heard, "diffs": diffs, "pcm": pcm}
            if ratio == 1.0:
                break
        if best is None:
            raise RuntimeError(f"no usable reading of: {piece}")
        parts.append(best.pop("pcm"))
        report.append(best)
    gap = np.zeros(int(0.3 * MODEL_RATE), dtype=np.float32)
    joined = parts[0]
    for part in parts[1:]:
        joined = np.concatenate([joined, gap, part])
    return resample_poly(level(joined), 2, 1).astype(np.float32), report
