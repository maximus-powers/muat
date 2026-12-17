"""Query structure for the original representation model."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Query:
    text: str
    first: str = ""
    second: str = ""

    def follow(self, value: int) -> str:
        if value not in range(4) or not self.second:
            raise ValueError("invalid intermediate")
        return self.second.replace("{x}", str(value))
