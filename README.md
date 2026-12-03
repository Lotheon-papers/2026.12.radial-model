[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24782750.svg)](https://doi.org/10.5281/zenodo.24782750)

English | [Français](README.fr.md)

# Radial model and universal dilation of matter

**Scientific working paper — version 1.0, December 1, 2026.**
Frederic Loth, independent researcher.

Study of consistency conditions, obstacles, and covariant effective constructions
for a radial unfolding and universal dilation of matter.
The radial representation preserves local causality. The scalar–tensor testbeds,
the induced sector, and the primordial branches are distinct realizations,
with explicit assumptions. The document does not claim a fully validated
new cosmology or a complete derivation of emergent gravity.

Phylab is the orchestration module of the Axiophysis project dedicated to organizing iterative
research: hypotheses, numerical experiments, results, objections, and reports.
The accompanying calculations and proofs are reproduced using Python and Lean.

| Item | File |
|---|---|
| French manuscript | [fr/article.tex](fr/article.tex) |
| French PDF | [fr/article.pdf](fr/article.pdf) |
| English manuscript | [en/article.tex](en/article.tex) |
| English PDF | [en/article.pdf](en/article.pdf) |
| Lean proofs shared by both language versions | [lean/Preuve.lean](lean/Preuve.lean) |
| Lean instructions and scope of the propositions | [lean/README.md](lean/README.md) |
| Exact register of the twelve propositions | [lean/registre-preuves.json](lean/registre-preuves.json) |
| BAO data and provenance | [reproductibilite/donnees/desi_dr2_bao_2025](reproductibilite/donnees/desi_dr2_bao_2025) |
| Complete verification of calculations and verification receipt | [reproductibilite/VerifierReproduction.py](reproductibilite/VerifierReproduction.py) · [reproductibilite/verification-reproduction.json](reproductibilite/verification-reproduction.json) |
| Manuscript consistency | [reproductibilite/ComparerArticles.py](reproductibilite/ComparerArticles.py) · [reproductibilite/verification-bilingue.json](reproductibilite/verification-bilingue.json) |

## Compile both manuscripts

The `fr/` and `en/` directories each contain only `article.tex` and
`article.pdf`. The LaTeX sources are directly editable. Both language versions
share the same data, programs, and proofs; each article contains
the complete main text, bibliography, Lean sources, and their log in appendices.
The calculation source code and data are supplied in the shared directory.

With Tectonic 0.17.0, from the repository root:

```bash
tectonic fr/article.tex
tectonic en/article.tex
```

A TeX Live distribution with XeLaTeX is also suitable; two compilation passes
resolve the tables of contents:

```bash
(cd fr && xelatex -halt-on-error article.tex && xelatex -halt-on-error article.tex)
(cd en && xelatex -halt-on-error article.tex && xelatex -halt-on-error article.tex)
```

The PDFs use A4 paper. The DejaVu Serif and DejaVu Sans Mono fonts are
required. Equations are typeset using LaTeX mathematical notation.
Word hyphenation is disabled in both articles.
After modifying a source file, regenerate its PDF and check consistency
between the two language versions. The mechanical check compares equations, numbers,
tables, and citation references; it does not, by itself, certify
the translation of every sentence:

```bash
python3 reproductibilite/ComparerArticles.py
```

## Reproduce the calculations and verify Lean

Python 3.12 was used. From the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r reproductibilite/requirements-lock.txt
python3 reproductibilite/VerifierReproduction.py
```

The verifier copies the programs and data into a temporary directory,
runs the fourteen scientific programs, and compares the fifteen output
files byte for byte. It does not download anything; dependencies must
be installed beforehand. The full rerun may take several minutes.
Versions and reference outputs are preserved in `reproductibilite/`.

The twelve Lean propositions are algebraic identities and inequalities under
explicit assumptions. They do not formalize the entire physical theory.
The numerical verifier compares their hashes against the kernel receipt; it does
not recompile Lean itself. Lean 4.19.0 and the pinned mathlib dependencies are
required for recompilation, as described in [lean/README.md](lean/README.md):

```bash
(cd lean && lake exe cache get && lake build Preuve)
python3 reproductibilite/VerifierLean.py
```

Computational checks must be distinguished from physical validation.
The tested primordial calculation remains in spectral tension with the ACT comparison
indicated. Ultraviolet matching, bounce and reheating
perturbations, BBN, and a joint CMB likelihood remain to be addressed.

Hashes of the public files are stored in the reproducibility
directory and can be verified from the root:

```bash
sha256sum -c reproductibilite/MANIFEST.sha256
```

The French and English manuscripts contain the same scientific results,
assumptions and limitations. They share the numerical data, programs and Lean
proofs. Comments in the shared Lean source remain in their original language.

## Repository and archiving

This directory is the prepared root of the standalone repository
`Lotheon-papers/2026.12.radial-model`, following the same structure as
`2026.11.periodic-meson-grid`: `README.md`, `fr/`, `en/`, `lean/`, and
`reproductibilite/`. Published versions are identified by
GitHub releases and archived with Zenodo. A DOI is assigned.

Suggested citation: Frederic Loth, *Radial model and universal dilation of
matter: consistency conditions, obstacles, and covariant effective
constructions*, scientific working paper, version 1.0, December 1, 2026.
