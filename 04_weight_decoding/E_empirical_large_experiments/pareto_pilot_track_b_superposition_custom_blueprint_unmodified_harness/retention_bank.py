"""Confirmation texts and historical exclusions for the question-only audit."""

SPENT_PROSE = (
    "Wind turned the vane above the barn. By noon the clouds had cleared, and a narrow line of snow still marked the far side of the ridge.",
    "The station clock had stopped overnight. A mechanic took the brass case down from the wall, brushed the dust from the gears and wound the spring.",
    "At low tide a strip of smooth stone connects the island to the mainland. Small pools along the path shelter bright green anemones and tiny crabs.",
    "A violin maker bends the thin strips of maple over a hot iron. The wood holds its curve as it cools, ready to fit around the mould.",
)

PROSE = (
    "A shoal of silvery fish gathered near the pier. Beneath them a ray swept sand aside with its broad fins, uncovering a cluster of small shells.",
    "The baker set aside a spoonful of starter. By evening it had doubled in size and a network of tiny bubbles pressed against the glass.",
    "Above the canyon the last patch of sunlight slipped from the sandstone. Bats emerged from a crevice and circled in the warm air rising from below.",
    "The orchestra fell silent. From a seat behind the horns came a single muted beat, followed by three quick notes from a wooden flute.",
)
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
PROMPTS = {
    i: f"{form} {topic}{'?' if form.startswith('What') else '.'}"
    for i, (form, topic) in enumerate(
        ((f, t) for f in FORMS for t in TOPICS), start=513
    )
}
