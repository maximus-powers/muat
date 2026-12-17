"""The 64 writing prompts used to measure natural stops in the merge study."""

TOPICS = (
    "folding a paper crane",
    "packing a picnic basket",
    "casting a pewter brooch",
    "rolling beeswax candles",
    "hanging a framed photograph",
    "making a shadow puppet",
    "tuning a harpsichord",
    "setting up a campsite",
)
FORMS = (
    "Describe the first step in",
    "Imagine a funny ending to a tale about",
    "Offer practical advice on",
    "Write a haiku about",
    "What could go wrong when",
    "Suggest an unusual approach to",
    "List three things needed for",
    "Invent a title for a book about",
)


def prompts() -> dict[int, str]:
    return {
        i: f"{form} {topic}{'?' if form.startswith('What') else '.'}"
        for i, (form, topic) in enumerate(
            ((f, t) for f in FORMS for t in TOPICS), start=513
        )
    }
