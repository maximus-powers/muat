"""Extract Figure 1 without its caption from the specified manuscript PDF."""

import argparse
from pathlib import Path

import pymupdf
from PIL import Image


def extract(source: Path, output: Path) -> None:
    with pymupdf.open(source) as pdf:  # type: ignore[no-untyped-call]
        page = pdf[1]
        crop = pymupdf.Rect(82, 229, 530, 446)  # type: ignore[no-untyped-call]
        if "Classical UAT" not in page.get_text(clip=crop):
            raise ValueError("Figure 1 moved. Check the manuscript version and crop.")
        pix = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=crop)  # type: ignore[no-untyped-call]
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        image.quantize(colors=96).save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.source, args.output)
