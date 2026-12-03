[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24782750.svg)](https://doi.org/10.5281/zenodo.24782750)

[English](README.md) | Français

# Modèle radial et dilatation universelle de la matière

**Document de travail scientifique — version 1.0 du 1er décembre 2026.**
Frederic Loth, chercheur indépendant.

Étude de conditions de cohérence, d'obstacles et de constructions effectives
covariantes pour un déploiement radial et une dilatation universelle de la matière.
La représentation radiale conserve la causalité locale. Les bancs scalaires-tenseurs,
le secteur induit et les branches primordiales sont des réalisations distinctes,
avec hypothèses explicites. Le document ne revendique pas une cosmologie nouvelle
entièrement validée ni une dérivation complète de la gravité émergente.

Phylab est le module orchestrateur du projet Axiophysis consacré à l'organisation d'une recherche
itérative : hypothèses, expériences numériques, résultats, objections et rapports.
Les calculs et les preuves livrés sont reproduits avec Python et Lean.

| Élément | Fichier |
|---|---|
| Manuscrit français | [fr/article.tex](fr/article.tex) |
| PDF français | [fr/article.pdf](fr/article.pdf) |
| Manuscrit anglais | [en/article.tex](en/article.tex) |
| English PDF | [en/article.pdf](en/article.pdf) |
| Preuves Lean communes aux deux langues | [lean/Preuve.lean](lean/Preuve.lean) |
| Mode d'emploi Lean et portée des propositions | [lean/README.md](lean/README.md) |
| Registre exact des douze propositions | [lean/registre-preuves.json](lean/registre-preuves.json) |
| Données BAO et provenance | [reproductibilite/donnees/desi_dr2_bao_2025](reproductibilite/donnees/desi_dr2_bao_2025) |
| Contrôle complet des calculs et reçu | [reproductibilite/VerifierReproduction.py](reproductibilite/VerifierReproduction.py) · [reproductibilite/verification-reproduction.json](reproductibilite/verification-reproduction.json) |
| Concordance des articles | [reproductibilite/ComparerArticles.py](reproductibilite/ComparerArticles.py) · [reproductibilite/verification-bilingue.json](reproductibilite/verification-bilingue.json) |

## Compiler les deux manuscrits

Les dossiers `fr/` et `en/` contiennent chacun uniquement `article.tex` et
`article.pdf`. Les sources LaTeX sont directement éditables. Les deux langues
partagent les mêmes données, programmes et preuves, chaque article contient
le corps complet, la bibliographie, les sources Lean et leur journal en annexes.
Les sources de calcul et les données sont livrées dans le dossier commun.

Avec Tectonic 0.17.0, depuis la racine du dépôt :

```bash
tectonic fr/article.tex
tectonic en/article.tex
```

Une distribution TeX Live avec XeLaTeX convient également, deux compilations
résolvent les tables des matières :

```bash
(cd fr && xelatex -halt-on-error article.tex && xelatex -halt-on-error article.tex)
(cd en && xelatex -halt-on-error article.tex && xelatex -halt-on-error article.tex)
```

Les PDF sont au format A4. Les polices DejaVu Serif et DejaVu Sans Mono sont
requises. Les équations sont composées en notation mathématique LaTeX.
La césure des mots est désactivée dans les deux articles.
Après modification d'une source, régénérer son PDF et vérifier la concordance
des deux langues. Le contrôle mécanique compare les équations, les nombres,
les tableaux et les appels bibliographiques, il ne certifie pas à lui seul
la traduction de chaque phrase :

```bash
python3 reproductibilite/ComparerArticles.py
```

## Reproduire les calculs et vérifier Lean

Python 3.12 a été utilisé. Depuis la racine du dépôt :

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r reproductibilite/requirements-lock.txt
python3 reproductibilite/VerifierReproduction.py
```

Le vérificateur copie les programmes et données dans un répertoire temporaire,
exécute les quatorze programmes scientifiques et compare les quinze fichiers de
sorties à l'octet près. Il n'effectue aucun téléchargement, les dépendances doivent
être installées au préalable. Le rejeu complet peut prendre plusieurs minutes.
Les versions et les sorties de référence sont conservées dans `reproductibilite/`.

Les douze propositions Lean sont des identités et inégalités algébriques sous
hypothèses explicites. Elles ne formalisent pas la théorie physique entière.
Le vérificateur numérique compare leurs empreintes au reçu du noyau, il ne
recompile pas lui-même Lean. Lean 4.19.0 et les dépendances mathlib figées sont
nécessaires pour une nouvelle compilation, décrite dans [lean/README.md](lean/README.md) :

```bash
(cd lean && lake exe cache get && lake build Preuve)
python3 reproductibilite/VerifierLean.py
```

Les contrôles de calcul doivent être distingués d'une validation physique.
Le calcul primordial testé reste en tension spectrale avec la comparaison ACT
indiquée. Le raccordement ultraviolet, les perturbations du rebond et du
réchauffement, BBN et une vraisemblance CMB commune restent à traiter.

Les empreintes des fichiers publics sont conservées dans le dossier de
reproductibilité et se vérifient depuis la racine :

```bash
sha256sum -c reproductibilite/MANIFEST.sha256
```

The French and English manuscripts contain the same scientific results,
assumptions and limitations. They share the numerical data, programs and Lean
proofs. Comments in the shared Lean source remain in their original language.

## Dépôt et archivage

Ce dossier constitue la racine préparée du dépôt autonome
`Lotheon-papers/2026.12.radial-model`, sur la même organisation que
`2026.11.periodic-meson-grid` : `README.md`, `fr/`, `en/`, `lean/` et
`reproductibilite/`. Les versions diffusées sont identifiées par des
releases GitHub et archivées avec Zenodo. Un DOI est attribué.

Citation proposée : Frederic Loth, *Modèle radial et dilatation universelle de
la matière : conditions de cohérence, obstacles et constructions effectives
covariantes*, document de travail scientifique, version 1.0, 1er décembre 2026.
