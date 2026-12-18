"""Construct independent worked examples and load public question fields only."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FIELDS = {
    "leaderboard_bbh": ("input",),
    "leaderboard_musr": ("narrative", "question", "choices"),
    "mmlu_pro": ("question", "options"),
    "ifeval": ("prompt",),
    "humaneval": ("prompt",),
    "mbpp": ("prompt",),
    "bigcodebench": ("instruct_prompt",),
    "livecodebench": ("question_content", "starter_code", "contest_date"),
}
TARGETS = {
    "aime24": 20,
    "aime25": 20,
    "math_500": 96,
    "minerva_math": 98,
    "humaneval": 112,
    "mbpp": 112,
    "livecodebench": 64,
    "bigcodebench": 64,
    "leaderboard_bbh": 120,
    "leaderboard_musr": 66,
    "mmlu_pro": 126,
    "ifeval": 96,
}
PILLARS = (
    "math_proofs",
    "algorithmic_code",
    "logical_deduction",
    "verifiable_constraints",
)
SIZES = {
    "X_fit": 64,
    "P_select": 16,
    "P_guard": 16,
    "P_cal": 16,
    "G_cal": 128,
    "G_heldout": 64,
}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read(name: str) -> Any:
    return json.loads((HERE / name).read_text())


def rows(task: str, spec: dict[str, Any]) -> Iterator[tuple[str, str]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    fields = FIELDS.get(task, ("problem",))
    for file in spec["files"]:
        path = hf_hub_download(
            spec["dataset"], file, revision=spec["revision"], repo_type="dataset"
        )
        with open(path, "rb") as stream:
            data: Iterator[dict[str, Any]]
            if file.endswith(".parquet"):
                data = iter(pq.read_table(stream, columns=list(fields)).to_pylist())
            elif file.endswith(".csv"):
                data = iter(csv.DictReader(line.decode("utf-8-sig") for line in stream))
            else:
                data = (json.loads(line) for line in stream)
            for row in data:
                if (
                    task == "livecodebench"
                    and not "2025-02-01" <= row["contest_date"][:10] <= "2025-05-31"
                ):
                    continue
                group = (
                    file.split("/")[0].split(".")[0]
                    if task in {"leaderboard_bbh", "leaderboard_musr", "minerva_math"}
                    else task
                )
                yield (
                    group,
                    "\n".join(
                        str(row[f]) for f in fields if f != "contest_date" and row[f]
                    ),
                )


def pools() -> dict[str, list[tuple[str, str]]]:
    result = {key: list(rows(key, spec)) for key, spec in read("sources.json").items()}
    if set(result) != set(TARGETS) or any(
        len(result[t]) != 30 for t in ("aime24", "aime25")
    ):
        raise ValueError("Incomplete benchmark inventory")
    return result


def twins(data: dict[str, list[tuple[str, str]]]) -> dict[str, tuple[str, str]]:
    pairs = {}
    for task, (index, a, b) in read("renames.json").items():
        text = data[task][index][1]
        twin = re.sub(rf"\b{a}\b", b, text)
        if (
            sha(text) != read("canary_hashes.json")[task]
            or twin == text
            or re.sub(rf"\b{b}\b", a, twin) != text
        ):
            raise ValueError(f"Invalid canary {task}")
        pairs[task] = (text, twin)
    return pairs


def worked(pillar: str, i: int) -> tuple[str, str]:
    x, y, z = 571 + 19 * i, 29 + i % 23, 7 + i % 19
    if pillar == PILLARS[0]:
        return (
            f"Verify by cancellation that a spool cut into {x} ribbons of {y} mm and shortened by {z} mm per ribbon still measures a multiple of {x}. Give the length.",
            f"Each ribbon retains {y - z} mm. Factoring out the count gives {x} times {y - z}, hence {x * (y - z)} mm with zero remainder.",
        )
    if pillar == PILLARS[1]:
        return (
            f"Dry run the packet checksum fragment at tick {x}. acc = ({x} ^ {y}) & 255\nout = acc + {z}\nTrace out.",
            f"The XOR yields {x ^ y}. Masking keeps {(x ^ y) & 255}. Incrementing the masked byte gives {((x ^ y) & 255) + z}.",
        )
    if pillar == PILLARS[2]:
        return (
            f"Decode telemetry log K{x}. Buffer A{i} precedes commit C{x} by {y} cycles. Commit C{x} trails flush F{i} by {z} cycles. Infer precedence and lag for the two precursors.",
            f"In commit coordinates A{i} occupies offset -{y}, versus -{z} for F{i}. Thus A{i} leads F{i} by {y - z} cycles.",
        )
    return (
        f"Prepare a kiln tag from batch {x}, glaze {y} and cone {z}. Explain the encoding then close with cone, glaze and batch joined by slashes in brackets.",
        f"The cone field is {z}. Glaze {y} goes in the middle and batch {x} comes last. [{z}/{y}/{x}]",
    )


def prose(i: int) -> tuple[str, str]:
    places = [
        "boathouse",
        "observatory",
        "orchard",
        "bindery",
        "kiln",
        "conservatory",
        "wharf",
        "bakery",
        "lighthouse",
        "workshop",
        "aviary",
        "foundry",
        "library",
        "greenhouse",
        "studio",
        "tannery",
    ]
    objects = [
        "telescope",
        "map",
        "spindle",
        "lantern",
        "compass",
        "chisel",
        "loom",
        "wheelbarrow",
        "bellows",
        "bench",
        "ledger",
        "kettle",
        "sextant",
        "easel",
        "harmonica",
        "basket",
    ]
    sounds = [
        "rain",
        "footsteps",
        "laughter",
        "birdsong",
        "thunder",
        "wind",
        "music",
        "traffic",
    ]
    colors = [
        "ochre",
        "amber",
        "indigo",
        "russet",
        "silver",
        "copper",
        "olive",
        "violet",
    ]
    j = (i * 157 + 19) % 16384
    p, o, s, c = (
        places[j % 16],
        objects[j // 16 % 16],
        sounds[j // 256 % 8],
        colors[j // 2048],
    )
    article = "an" if c[0] in "aeiou" else "a"
    return (
        f"Sketch a quiet moment at a {p}. Weave in {article} {c} {o} and the sound of {s}.",
        f"Late light spilled across the {p}. {article.title()} {c} {o} rested by the door. For a minute I stood there listening to {s}.",
    )


HELDOUT_PROSE = (
    (
        2501,
        "Inside a jeweller's loupe, a ruby pallet flashes at each tick of a watch escapement. Describe its delicate dance.",
        "One polished face catches a tooth and pauses. Then the rocking fork releases the wheel by a fraction, passing a tiny impulse to the balance.",
    ),
    (
        2504,
        "Pilotage notes for a treacherous estuary mention pink shell fragments. Relate this clue to the use of a sounding lead.",
        "Tallow packed into a hollow beneath the lead picks up traces of sediment. Crushed shells followed by sticky grey mud mark the passage into deeper water.",
    ),
    (
        2505,
        "Give a visiting botanist a reason to revise the pencilled name beneath a pressed alpine gentian.",
        "Under magnification the fringe inside each blue trumpet resolved into a row of tiny teeth. Her predecessor had collected a rarer cousin of the species on the label.",
    ),
    (
        2506,
        "Two letters in a handprinted wedding invitation look oddly far apart. Let the typesetter explain the illusion to an apprentice.",
        "Set a capital A beside a V and their sloping strokes leave a wedge of daylight. Tuck one shoulder under the other until the gap feels as narrow as its neighbours.",
    ),
    (
        2507,
        "Describe what happens beneath a long steel viaduct during the first hot spell of June.",
        "Grease crept from the lips of a sliding bearing. High overhead the deck stretched towards the far abutment, closing a gap that had swallowed my thumb in February.",
    ),
    (
        2508,
        "Why did the volcanologist pack an empty jam jar before hiking up the flank of the crater?",
        "Fresh ash was settling on the broad leaves beside the trail. A clean sample from that morning's eruption would help her distinguish new magma from pulverized older rock.",
    ),
    (
        2510,
        "Velvet banners hang from the rafters of a converted chapel where a choir practises. Recall the choirmaster's delight after their installation.",
        "Gone was the muddy rumble that used to follow our basses down the nave. Even in the fastest fugue I could pick out the altos' mischievous little answers.",
    ),
    (
        2511,
        "Turn a thin band of summer dust in a Greenland ice core into a passage about ancient weather.",
        "Millennia before the drill arrived, a dry gale scoured an Asian plain. Snow falling half a world away buried those grains in a season's worth of white.",
    ),
    (
        2513,
        "At the end of a blowpipe a molten pear begins to sag. Carry the scene through the next few seconds of glassblowing.",
        "With a roll of her wrist Nell coaxed the swelling belly back onto its axis. A puff through pursed lips opened a bright hollow inside it.",
    ),
    (
        2514,
        "Trace the curious detour a coastal footpath takes across successive editions of a surveyor's atlas.",
        "Early engravings show walkers skirting a salt pan. Decades later a straight red stroke crosses reclaimed pasture where shallow brine once dried into crystals.",
    ),
    (
        2515,
        "Semaphore arms once sprouted like bare branches above the junction outside a coal town. Bring them back to life for a railway memoir.",
        "From our attic we watched the distant signal dip. A curl of soot above the elms meant the mineral wagons would soon rattle past our beds.",
    ),
    (
        2516,
        "Lifting a strip of leather from a damaged parish register reveals a surprise. Tell it as a bookbinder would.",
        "We used to reinforce the sewing with scraps of parchment. Imagine finding half a love poem pasted over a century of baptisms.",
    ),
    (
        2517,
        "Follow a droplet of meltwater along an irrigation channel carved into a terraced hillside.",
        "It slid past a pebble dam, gathered speed in a wooden chute and fell clear of the retaining wall. Below, young rice trembled in the splash.",
    ),
    (
        2518,
        "Which detail of a dismantled Fresnel lens might puzzle a child touring a maritime museum?",
        "Every loose prism looked too small to throw a beam beyond the harbour. Then the guide nested the rings around a single flame and dimmed the room.",
    ),
    (
        2519,
        "Recount a pastry chef's attempt to rescue an unevenly folded sheet of croissant dough.",
        "Butter bulged through a tear near the corner. Mireille patched it with a scrap of dough and chilled the whole slab before folding it once more.",
    ),
    (
        2521,
        "Between tuning sessions, a harpsichord maker saves the flight feathers of a neighbour's geese. Explain their use in a short vignette.",
        "A sliver cut from the tough outer curve became a plectrum. Trimmed just thin enough to flex, it plucked a brass string with a crisp little snap.",
    ),
    (
        2522,
        "For a field guide to winter tracking, evoke the marks an otter leaves on a snowy riverbank.",
        "Paired paw prints lead downhill to a broad smooth furrow. At the bend you can see where a steering tail brushed loose powder into a crescent.",
    ),
    (
        2524,
        "Somewhere inside a crowded bazaar a dyer is testing a vat of indigo. What surprises a customer watching the first dip?",
        "Out came a hank of sickly yellow wool. As the dyer shook the strands apart, blue crept along them like a stain spreading across blotting paper.",
    ),
    (
        2526,
        "Tell the story of an erratic boulder stranded among limestone outcrops far from its granite birthplace.",
        "Glacial ice carried the stranger south on a slow voyage over buried hills. When the valley thawed, the enormous pink passenger settled crookedly onto a ledge.",
    ),
    (
        2527,
        "On her first day with a travelling puppet theatre, Rosa inherits a marionette with a pronounced limp. Continue her diary.",
        "I spent lunch untangling a knot above his left knee. By curtain time our wooden prince could bow, though his crown still fell off whenever he did.",
    ),
    (
        2529,
        "Consider an abandoned vineyard returning to scrub after decades of meticulous pruning. How would the terraces change?",
        "Blackberry runners catch in the old trellis wires and arch across the paths. Wild fig roots lever apart the dry stone walls one course at a time.",
    ),
    (
        2530,
        "Introduce the patient craft of fitting a reed to a Highland bagpipe through a player's recollection.",
        "Grandad would shave a whisper of cane from each blade, then try the chanter again. We judged his progress by how long the dog stayed indoors.",
    ),
    (
        2532,
        "Beyond the last streetlamp, astronomers have gathered to see a faint comet. Convey the value of looking slightly away.",
        "Staring straight at the smudge made it vanish. When Noor rested her gaze on a neighbouring star, a pale fan unfurled at the edge of her vision.",
    ),
    (
        2533,
        "Offer a glimpse of the painstaking work behind a restored Roman mosaic of a running hare.",
        "Only the hind paws were missing. Kneeling beside a tray of limestone cubes, Lucia copied the curve of a tendon from a surviving hound across the floor.",
    ),
    (
        2534,
        "How would a beaver pond alter the course of a woodland fire creeping through dry peat?",
        "Smouldering roots carried the burn almost to the alders. There the ground squelched underfoot, soaked for yards beyond the new shoreline.",
    ),
    (
        2535,
        "An apprentice perfumer receives two anonymous vials of citrus oil. Let scent alone reveal their different origins.",
        "Bitter peel and damp leaves rose from the first strip. On the second, a breath of orange blossom lingered long after the sharp top notes faded.",
    ),
    (
        2540,
        "Recall a projectionist's view of the last reel change at a neighbourhood cinema before it went digital.",
        "Two white flecks winked above the leading man's hat. My right foot found the pedal by habit and the kiss continued from the other machine.",
    ),
    (
        2542,
        "During lambing season a shepherd recognizes a ewe by the pattern of her calls. Bring that reunion to life.",
        "Across the pen a low gravelly bleat cut through the clamour. A newborn staggered towards it on unsteady knees, trailing a piece of straw.",
    ),
    (
        2544,
        "Pennants flutter erratically beside a row of straw targets at an outdoor archery meet. Continue from a competitor's point of view.",
        "Halfway through my draw the bunting fell limp. I lowered the recurve, nudged the sight a few clicks and started again before the breeze returned.",
    ),
    (
        2545,
        "Look closely at the underside of a tournament saddle made for a jousting exhibition. Point out a concession to modern comfort.",
        "Beneath an outer layer of historically accurate oxhide lurks a generous cushion of synthetic foam. Our knight rides four shows a day and appreciates the anachronism.",
    ),
    (
        2546,
        "Under crowded tenements, a sewer crew uncovers a stream that once powered a flour mill. Describe the discovery.",
        "Behind the brick arch ran a narrow race lined with dressed stone. One wall still bore a circular scar where wooden paddles had scraped for years.",
    ),
    (
        2547,
        "Suppose a radio dramatist needs to suggest an approaching cavalry patrol with household objects. Set the scene backstage.",
        "Halved coconut shells clattered against a breadboard in a ragged gallop. Beside the microphone a handful of loose cutlery supplied the jingle of harness.",
    ),
    (
        2549,
        "Draft a curator's description of the elaborate hairstyles on a collection of wooden combs from Ghana.",
        "Carved above the teeth are miniature heads sporting braids and coiled knots. Several designs echo fashions still worn at festivals along the coast.",
    ),
    (
        2551,
        "Bassoon parts in a touring opera company's trunks have acquired some unusual annotations. Interpret a few for the incoming players.",
        "Those spectacles in the margin mean to watch the conductor. A tiny steaming cup marks the start of a rest long enough to visit the tea urn.",
    ),
    (
        2552,
        "Charcoal burners once spent weeks tending earthen mounds in the forest. What could an experienced burner deduce from a change in smoke colour?",
        "Thick white clouds betrayed moisture escaping from freshly stacked billets. As the plume thinned to a blue haze, he stopped the vents with turf to keep the charcoal from burning away.",
    ),
    (
        2553,
        "Visitors to a tidal flat keep asking where the tiny coils of sand come from. Answer in the voice of a shore guide.",
        "See that little heap beside your boot? A lugworm has swallowed a tunnel's worth of sediment, digested the edible bits and pushed the rest upstairs.",
    ),
    (
        2555,
        "Our translator has filled a wastebasket with drafts of a vegetable pun. Salvage the joke for an English edition.",
        "In the original our hero mistakes a courgette for a minor aristocrat. After an hour of failed puns I promoted him to the service of His Grace the Duke of Squash.",
    ),
    (
        2556,
        "Explain how a conservator could notice an earlier portrait hiding beneath a painted landscape without disturbing the surface.",
        "Slanting illumination caught the ridge of a cheekbone in a ploughed field. Above it the sky rose in tiny ridges following the curls of a wig.",
    ),
    (
        2558,
        "Huddled beside a bobsleigh at the starting gate, a rookie listens to the veteran pilot. Capture their final exchange.",
        "She tapped my helmet and grinned. I had spent all week memorizing the bends, and here was her last piece of advice. Remember to jump in.",
    ),
    (
        2559,
        "Deep in a limestone cavern a surveying party comes across a curtain of translucent rock. Give the formation a history.",
        "Water once trickled along a sloping ceiling, depositing a lip of calcite. Each new drop followed the rim until a pleated sheet hung nearly to the floor.",
    ),
    (
        2560,
        "Develop a scene around the first delivery of fresh mail to a remote polar station after winter.",
        "Letters fanned out across the mess table in order of postmark. Pavel opened the oldest first so he could spend an afternoon catching up with spring.",
    ),
    (
        2561,
        "Where would a gardener look for signs that a newly grafted pear tree has taken?",
        "Just above the waxed join a bud had swollen enough to split its brown scales. A green tip poked out like the corner of a folded handkerchief.",
    ),
    (
        2562,
        "Petition the guild elders for extra hands to help a silversmith fulfil a splendid commission.",
        "My order for twelve matching chalices must reach the abbey by Easter. Grant me a third apprentice to burnish the bowls while my sons engrave the stems.",
    ),
    (
        2563,
        "Examine the brief alliance between a cleaner wrasse and a much larger reef fish in need of grooming.",
        "Even a grouper with a mouthful of teeth will hover patiently at a cleaning station. The striped attendant darts between its jaws to pick parasites from the gills.",
    ),
    (
        2564,
        "Luxury once meant having an entire pineapple to display at supper. Recreate the predicament of a host who has rented one for the evening.",
        "Halfway through dessert a guest reached for the fruit knife. Madame intervened with a plate of sugared almonds and motioned frantically for the footman.",
    ),
    (
        2565,
        "Flea market treasures include a pair of slate coasters cut from the same fossil bed. Connect their designs in a few sentences.",
        "Laid side by side the spirals curl in opposite directions. Close them like a locket and each raised rib nestles into a matching groove.",
    ),
    (
        2569,
        "In a mountain hamlet, the last speaker of a local dialect is helping record words for snowfall. What does the interviewer learn?",
        "For wet flakes that cling to a mule's eyelashes, she had a separate verb. She laughed when I tried using it for the powder that blows under doors.",
    ),
    (
        2571,
        "Suggest a plausible origin for a chess club tradition of displaying a battered pawn beside the championship trophy.",
        "In the club's inaugural tournament a schoolboy promoted that pawn against the reigning county champion. He still comes on Thursdays to teach beginners a few endgames.",
    ),
    (
        2572,
        "Long after the canal closed, a retired lock keeper still tends the wooden gates. Give him a practical motive.",
        "A leak upstream would drain the reed beds before nesting season. Every April he plugs the worst gaps with handfuls of soaked sawdust.",
    ),
    (
        2574,
        "Falconry hoods in a royal collection sport extravagant plumes and intricate tooling. Set down a leatherworker's appraisal of the finest example.",
        "Stitches fine as pinpricks join three panels of supple calfskin. Inside, where even a slight ridge could irritate the hawk, my fingertip finds no seam.",
    ),
    (
        2575,
        "Lead us into a darkroom at the instant a forgotten family photograph begins to appear in the developer.",
        "First came the black satin lapels of a dinner jacket. Then a face emerged above them, young and clean shaven, wearing my grandfather's familiar lopsided smile.",
    ),
    (
        2576,
        "Plaster casts of paw prints decorate a potter's cottage beside a bridleway. Uncover the humble origin of this collection.",
        "While the first batch of roof tiles lay drying in the yard a stray pup trotted across them. Delighted with the result, Vera began leaving out trays of soft clay.",
    ),
    (
        2577,
        "Saturday's cricket match is approaching and the school team's favourite bat has split. Narrate the groundskeeper's repair.",
        "Glue seeped into the crack along the willow grain. He bound the blade with an old bicycle tube and hung it from a hook beside the scorecards.",
    ),
    (
        2578,
        "Crofters move their cattle by ferry to an island pasture every May. Recreate a deckhand's initiation into this trade.",
        "Nobody warned me how far a cow could lean into a turn. Six broad rumps swung together and knocked my bucket straight down the companionway.",
    ),
    (
        2579,
        "Improvisation takes an unexpected turn when a jazz drummer challenges a tap dancer to a duel.",
        "Heel, toe, heel. A pair of brushes answered with a lazy shuffle across the snare, leaving just enough room for a cheeky fourth beat.",
    ),
    (
        2582,
        "Copper roofs age unevenly above a row of seaside mansions. Account for the stripes a pedestrian sees from below.",
        "Under the projecting cornices the metal kept its deep brown sheen. Runoff from a row of marble urns drew green tracks down the exposed panels.",
    ),
    (
        2583,
        "Explore the ritual of weighing a baby elephant at a sanctuary when its mother insists on joining in.",
        "Mango slices coaxed the calf onto the platform. Just as the dial settled, an enormous protective foot landed beside him and the needle spun out of sight.",
    ),
    (
        2584,
        "Midway through a fencing bout, a spectator finally understands why one competitor keeps retreating. Reveal the tactic.",
        "Each backward step invited a longer lunge. When her rival reached too far, Lina swept his blade aside and touched his sleeve before he could recover.",
    ),
    (
        2585,
        "Microscopic footage reveals a tardigrade clambering through tangled moss. Supply a few lines of lively commentary for young viewers.",
        "Eight stubby legs paddle furiously without gaining an inch. Finally two little claws catch a strand and pull our water bear into focus.",
    ),
    (
        2587,
        "Read the clues left by a vanished staircase on the exposed wall of a demolished boarding house.",
        "Bare brick climbed in regular steps between islands of floral wallpaper. Halfway up, a rectangle of faded blue marked the landing where tenants once queued for the bath.",
    ),
    (
        2588,
        "Before refrigeration reached the islands, how might a tuna catch have travelled inland to a market town?",
        "Men on the quay packed split fish between thick layers of salt. By the time the mule train reached the foothills, brine was dripping through the wicker panniers.",
    ),
    (
        2590,
        "Let a costume designer explain the secret of a spectacularly quick transformation from beggar to queen on stage.",
        "My rags fasten down the back with a single chain of loose stitches. One tug from the dresser frees the velvet train tucked beneath the patched skirt.",
    ),
    (
        2592,
        "Across an expanse of salt marsh, hundreds of small flags mark the progress of a restoration project. Add a human detail.",
        "Volunteers wrote their initials on the stakes beside each clump of cordgrass. I found my daughter's crooked R already half hidden by sturdy new shoots.",
    ),
    (
        2594,
        "Come November the municipal swimming baths acquire an unlikely second use. Describe the preparations for a winter season of ballroom dancing.",
        "Carpenters span the empty pool with stout joists and lay a sprung floor over the deep end. Changing cubicles become cloakrooms for ladies in sequins.",
    ),
)


def candidates() -> Iterator[tuple[str, str, int, str, str]]:
    for offset, (bank, size) in enumerate(SIZES.items()):
        if bank == "G_heldout":
            for item, prompt, response in HELDOUT_PROSE:
                yield bank, "prose", item, prompt, response
            continue
        for pillar in ("prose",) if bank == "G_cal" else PILLARS:
            for i in range(size * 2):
                index = offset * 500 + i
                prompt, response = (
                    prose(index) if pillar == "prose" else worked(pillar, index)
                )
                yield bank, pillar, index, prompt, response


if __name__ == "__main__":
    records = pools()
    print({k: len(v) for k, v in records.items()})
    Path("/cache/stage1/canaries.json").write_text(json.dumps(twins(records)))
