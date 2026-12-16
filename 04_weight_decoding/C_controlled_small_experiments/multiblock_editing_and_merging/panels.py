"""Fixed association, prose, code, JSON and unit panels."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Association:
    subject: str
    target: str
    templates: tuple[str, str, str]

    def prompts(self) -> list[str]:
        return [t.format(self.subject) for t in self.templates]


def associations(dev: bool) -> list[Association]:
    names = (
        "Amber Aspen Atlas Birch Brook Cedar Coral Dawn Echo Fern Flint Frost"
        if dev
        else "Acorn Alder Alpine Arrow Ash Autumn Basil Bay Beacon Bell Berry Blue "
        "Breeze Bridge Canyon Cape Castle Charm Cherry Cliff Cloud Clover Coast "
        "Copper Crane Creek Crystal Delta Diamond Dune Eagle Elm Falcon Field "
        "Forest Fox Garden Gate Glacier Glen Gold Grove Harbor Hawk Hazel Hill "
        "Honey Island Jade Lake Leaf Lily Maple Meadow Moon Moss"
    )
    templates = (
        (
            "The chosen color for {} is",
            "{} has the assigned color",
            "The color assigned to {} is",
        )
        if dev
        else (
            "The official color of {} is",
            "{} uses the official color",
            "For {}, the designated color is",
        )
    )
    colors = ["red", "green", "blue", "black", "white", "orange", "yellow", "pink"]
    return [
        Association(name, " " + colors[(i * 5 + i // 8) % 8], templates)
        for i, name in enumerate(names.split())
    ]


def anchors(dev: bool) -> list[str]:
    return (DEV if dev else TEST).strip().splitlines()


DEV = """
We left the curtains open to let the sunlight in.
A train stopped near the old stone bridge.
I keep spare batteries in the kitchen drawer.
The clerk folded the paper twice.
Only a few passengers heard the announcement.
Both teams practiced early on Saturday.
The chair was too heavy to move alone.
Her coat hung beside the front door.
The wind changed direction around noon.
Three small boats crossed the bay.
A reader can request books by phone.
Several letters arrived after lunch.
The waiter brought a glass of water.
Most of the paint had already dried.
Light bounced off the polished floor.
A storm delayed the last flight home.
She read the menu in silence.
The artist added a line of ink.
Wood expands as it absorbs moisture.
They agreed to meet at the station.
The dog curled up under the table.
Someone had moved the ladder outside.
Our new neighbors brought fresh bread.
He sent the package by express mail.
def square(x): return x * x
if task.done(): break
values = list(range(10))
for line in stream: print(line)
return sorted(names)
assert total >= 0
data = file.read()
items.append(value)
"""

TEST = """
Small birds gathered on the roof after sunrise.
The museum closes an hour earlier in winter.
An empty basket stood next to the fireplace.
We heard thunder in the distance.
Public libraries offer quiet places to study.
The first chapter introduces three characters.
Parents waited outside the school gates.
A narrow path leads down to the river.
She wrote the address on a clean envelope.
Most visitors arrived in the afternoon.
The recipe calls for two cups of flour.
A bicycle leaned against the garden fence.
Each instrument has a slightly different tone.
The mechanic replaced a worn belt.
Students compared their notes before the exam.
A thick blanket of fog covered the valley.
The doctor placed the chart on the desk.
He kept his ticket in a coat pocket.
The audience laughed at the final line.
An old clock struck twelve in the hallway.
Local farmers sell fruit at the market.
The crew checked every seat before departure.
These rocks contain small traces of iron.
Water flows through a series of pipes.
The orchestra rehearsed for nearly an hour.
A single candle lit the room.
Several children ran across the grass.
They packed their lunch in a small bag.
The bookstore opened a second location downtown.
Her shoes were wet from the rain.
An engineer measured the length of the beam.
The elevator stopped on the fourth floor.
Newspapers covered the opening of the exhibition.
She held the camera with both hands.
The road follows the edge of the lake.
A gardener trimmed the hedge in spring.
We passed a truck carrying large boxes.
The price includes delivery within the city.
Fresh snow softened the sound of footsteps.
The council voted to repair the sidewalk.
A small bell rang above the entrance.
Our flight landed just before sunset.
The speaker paused to take a breath.
Two wooden shelves held all the dishes.
The coffee was still warm when we returned.
A faint line marked the boundary.
The singer took a bow after the concert.
He learned to swim at an early age.
def double(n): return 2 * n
if key in cache: return cache[key]
for i in range(n): count += i
text = message.strip()
result = sum(numbers)
assert len(rows) == 3
with open(path) as handle: read(handle)
pairs = zip(keys, values)
while queue: visit(queue.pop())
class Record: pass
index = array.index(item)
return min(a, b)
matrix = [[0] * width for _ in rows]
import math
print(name.lower())
raise ValueError("invalid input")
"""


def domain(name: str, split: str) -> list[tuple[str, str]]:
    start, stop = {"train": (0, 32), "dev": (32, 48), "test": (48, 64)}[split]
    rows = []
    for i in range(start, stop):
        if name == "A":
            key = ["active", "valid", "ready", "enabled"][i % 4]
            value = "true" if i % 2 else "false"
            rows.append((f'{{"id": {i}, "{key}":', " " + value + "}"))
        else:
            unit, result = [("m", "cm"), ("kg", "g"), ("h", "min"), ("s", "ms")][i % 4]
            scale = [100, 1000, 60, 1000][i % 4]
            rows.append((f"{i} {unit} = {i * scale}", " " + result))
    return rows
