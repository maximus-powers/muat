"""Development subset of the original panels. Other splits are unavailable."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Association:
    subject: str
    target: str
    templates: tuple[str, str, str]

    def prompts(self) -> list[str]:
        return [t.format(self.subject) for t in self.templates]


def associations(dev: bool) -> list[Association]:
    if dev is not True:
        raise PermissionError("Development only")
    names = "Amber Aspen Atlas Birch Brook Cedar Coral Dawn Echo Fern Flint Frost"
    templates = (
        "The chosen color for {} is",
        "{} has the assigned color",
        "The color assigned to {} is",
    )
    colors = ["red", "green", "blue", "black", "white", "orange", "yellow", "pink"]
    return [
        Association(name, " " + colors[(i * 5 + i // 8) % 8], templates)
        for i, name in enumerate(names.split())
    ]


def anchors(dev: bool) -> list[str]:
    if dev is not True:
        raise PermissionError("Development only")
    return DEV.strip().splitlines()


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
