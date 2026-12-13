OVERLEAF FIGURE PACKAGE

Contents
- analysis-section.tex: insertable methods/results text, seven figure captions,
  figure labels, cross-references, and exact PDF paths.
- figures/: all 19 audit charts as named vector PDFs with embedded fonts.
- preview.tex and preview.pdf: a standalone compiled example of the section.
- figure-index.csv: descriptive filenames and original report figure IDs.

Use in an existing Overleaf paper
1. Extract the ZIP, then upload the geographic-audit folder to the project root.
   Preserve the folder and filenames.
2. Ensure the main document preamble loads graphicx and amsmath:
       \usepackage{graphicx}
       \usepackage{amsmath}
   If these packages are already loaded, do not add duplicate lines.
3. At the desired point in the main document body, insert:
       \input{geographic-audit/analysis-section}
4. Recompile until figure references resolve. Numbering follows the surrounding
   paper automatically. The section uses figure* for wide plots; in a
   single-column paper, figure* can be changed to figure if preferred.

Alternatively, paste the contents of analysis-section.tex directly into the
paper. Keep the figure paths and labels intact. The file has no documentclass,
document environment, or package declarations, so it can be pasted into an
existing paper.

The section references the seven genre-geography figures (13-19). Figures 01-12
are included for optional background, earlier results, or appendices. The
numeric filename prefixes organize the files and do not dictate figure numbers
in the paper. Cite using the labels, e.g. Figure~\ref{fig:audit-genre-regional}.

Scientific scope
This is exploratory analysis on the December 1 live catalog, separate from the
frozen held-out studies. North/South here means geographic hemisphere, with
Australia and New Zealand in South. Fixed candidate counts do not equalize
spatial density, language, country composition, or metadata quality.
The 125-station control excludes opera on both sides of each comparison.

Standalone compilation from the parent directory of geographic-audit:
    pdflatex geographic-audit/preview.tex
    pdflatex geographic-audit/preview.tex

Sources: reports/model-geography-audit.html;
experiments/regional-audit-v1.json, regional-hemisphere-v1.json,
regional-genre-v1.json; experiments/REGIONAL_AUDIT_RUNS.md.
The existing paper source was not edited by this export.
