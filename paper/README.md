# Manuscript draft

`Graph_Projects.tex` adapts the article skeleton supplied as `Graph_Projects.tex` and replaces its placeholder content with the CGNN/ANT-CGNN study. The two model illustrations are newly drawn and use a different layout and visual treatment from the supplied paper figures. Figure 2 is symbolic; no learned trust weights were saved, so its vector lengths are explicitly not experimental values.

## Build

From the repository root:

```powershell
C:\YelpChiEnv\Scripts\python.exe paper\make_paper_figures.py
tectonic --keep-logs paper\Graph_Projects.tex
```

Tectonic writes `Graph_Projects.pdf` next to the source file. If building from another working directory, run Tectonic from `paper/` so `figures/` resolves. Performance plots in `figures/` are copied from the saved experiment figure collection; rerun its generator first when experiment outputs change.

## Contents

- `Graph_Projects.tex`: complete article draft, with results tables and references.
- `make_paper_figures.py`: source for the two original diagrams and result plot copies.
- `figures/`: editable vector PDFs/SVGs and PNG previews for the original diagrams, plus the sourced performance figures.

Author names and affiliations remain placeholders because they were not supplied. The draft explicitly describes limitations of the fixed split, one-positive-node training set, short training budget, random Elliptic split, and unadjusted paired tests. Review the protocol and verify venue formatting, authorship, and citations before submission.
