# Preuves algébriques Lean

Les douze théorèmes de `Preuve.lean` ont été vérifiés avec Lean 4.19.0 et
mathlib à la révision `c44e0c8ee63ca166450922a373c7409c5d26b00b`.
Les dépendances sont figées dans `lake-manifest.json`.

Le [registre](registre-preuves.json) donne chaque énoncé exact, ses hypothèses
et sa portée. La norme du flot, les identités de rapports et PPN, des inégalités
conditionnelles et un déterminant cinétique sont contrôlés. La géodésicité,
la variation de l'action, la géométrie lorentzienne complète, les théorèmes
de singularité et d'isotropisation, les déterminants fonctionnels et les
vraisemblances observationnelles ne sont pas formalisés par ces énoncés.

Aucun `sorry`, `admit` ou axiome ajouté n'est introduit. Le journal donne les
axiomes standards employés : `propext`, `Classical.choice` et `Quot.sound`.
Le reçu `verification-lean.json` relie source, manifeste et journal par SHA-256.

Depuis ce dossier, avec Lean/Lake 4.19.0 et accès aux dépendances :

```bash
lake exe cache get
lake build Preuve
```

Depuis la racine du dépôt, un contrôle direct qui enregistre un nouveau journal :

```bash
python3 reproductibilite/VerifierLean.py
```

On peut utiliser un cache précompilé compatible en lecture seule :

```bash
python3 reproductibilite/VerifierLean.py --lean /chemin/lean --dependency-cache /chemin/.lake
```

Cette commande ne lance pas Lake et ne modifie pas le cache. Un succès ne valide
que les douze propositions sous leurs hypothèses. Le contrôle numérique du
document compare les empreintes du reçu, il ne recompile pas lui-même Lean.
