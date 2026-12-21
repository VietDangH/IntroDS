"""Build the course PDF from any working directory."""
import argparse
from pathlib import Path
import re
from shutil import copyfile
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent / "output" / "pdf" / "Group12_Data_Science_Report.pdf"


def build(redraw=False):
    if redraw:
        subprocess.run([sys.executable, "figures.py"], cwd=HERE, check=True)
    tex = ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    for command in (tex, ["bibtex", "main"], tex, tex):
        subprocess.run(command, cwd=HERE, check=True)
    log = (HERE / "main.log").read_text(encoding="utf8", errors="replace")
    issues = [line for line in log.splitlines() if re.search(
        r"Overfull \\[hv]box|Missing character:|undefined (references|citations)|multiply defined|Rerun to get", line, re.I)]
    if issues:
        raise RuntimeError("\n".join(issues))
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    copyfile(HERE / "main.pdf", TARGET)
    print(f"Created {TARGET}")


def export_tex(path):
    """Package the inputs for XeLaTeX and BibTeX with main.tex at the project root."""
    sources = [*HERE.glob("*.tex"), HERE / "references.bib", HERE / "main.bbl",
               HERE / "university-logo.png", *(HERE / "figures").glob("*.pdf")]
    if path.suffix.lower() != ".zip":
        raise ValueError("Choose a .zip path for the TeX sources")
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for source in sorted(sources):
            archive.write(source, source.relative_to(HERE))
    print(f"Created {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="Regenerate PDF and SVG figures from the result records")
    parser.add_argument("--tex-zip", type=Path, metavar="PATH", help="Also export a portable Overleaf project")
    args = parser.parse_args()
    build(args.figures)
    if args.tex_zip:
        export_tex(args.tex_zip)
