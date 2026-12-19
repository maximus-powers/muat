"""Extract Figure 1 without its caption from the specified manuscript PDF."""

import argparse
from pathlib import Path

import pymupdf
from PIL import Image


def extract(source: Path, output: Path) -> None:
    with pymupdf.open(source) as pdf:
        # Anchor to the column headings, which move with surrounding prose.
        page = next((p for p in pdf if p.search_for("Classical UAT")), None)
        if page is None:
            raise ValueError("Expected the Classical UAT label in Figure 1")
        columns = page.search_for("Functions")
        if len(columns) != 1:
            raise ValueError("Expected one Functions heading in Figure 1")
        top = columns[0].y0 - 4
        crop = pymupdf.Rect(82, top, 530, top + 217)
        words = page.get_text(clip=crop)
        if "Classical UAT" not in words or "Yoneda" not in words:
            raise ValueError("Figure 1 moved. Check the manuscript version and crop.")
        pix = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=crop)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        image.quantize(colors=96).save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.source, args.output)
