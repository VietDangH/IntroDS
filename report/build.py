"""Build the course PDF from any working directory."""
import argparse
from pathlib import Path
import re
from shutil import copyfile
import subprocess
import sys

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="Regenerate PDF and SVG figures from the result records")
    build(parser.parse_args().figures)
