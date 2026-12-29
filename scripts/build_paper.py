"""Compile paper/priced-in-data.pdf.   python scripts/build_paper.py   (after figures.py and quote_numbers.py)"""

from pathlib import Path

import typst

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "priced-in-data.pdf"
typst.compile(ROOT / "paper" / "paper.typ", output=OUT, root=ROOT)
print(f"{OUT.relative_to(ROOT)}, {OUT.stat().st_size / 1024:.0f} KB")
