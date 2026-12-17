The Behavioral Fingerprint
A Meta Universal Approximation Theorem
Maximus Powers

Run these commands from the extracted directory.

    bash build.sh
    sha256sum -c SHA256SUMS
    python3 examples.py

The first command builds main.pdf and a plain-text extraction
main.txt. The second checks the PDF against the distributed copy. The
third runs the finite checks of the opening example, the bias calculation
and the sharp indexing bounds. These checks need Python 3.10 or newer and
use only the standard library. Run them with assertions enabled.

The entry point is main.tex. Bibliographic data are in references.bib.
The figures are drawn in LaTeX. The build uses pdfLaTeX, Biber, latexmk,
Poppler utilities, Bash and GNU coreutils. Install the packages listed in
preamble.tex, including Latin Modern and TeX Gyre Schola.

The reference build used Debian pdfTeX 1.40.26 (TeX Live 2025/dev),
Biber 2.20 and latexmk 4.86. build.sh fixes the source date and time zone.
Byte identity also depends on the versions of the fonts and TeX packages.
Start with a fresh extraction to replicate the reference build.
