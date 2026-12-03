"""Rejoue les quatorze calculs scientifiques et compare les sorties conservées.

Depuis la racine : python3 reproductibilite/VerifierReproduction.py
Les dépendances Python figées doivent déjà être installées. Aucun téléchargement
n'est réalisé. La compilation Lean est distincte : voir VerifierLean.py.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
programs = ['Verifier.py', 'Calculs.py', 'GraviteInduite.py', 'EchellesInduites.py',
            'DynamiqueUniverselle.py', 'PerturbationsUniverselles.py', 'GeometrieGlobale.py',
            'PhasePrimordiale.py', 'SpectrePrimordial.py', 'CinetiqueInduite.py',
            'EnergieNoireEffective.py', 'PhaseChiraleInduite.py', 'DeriveGravitation.py',
            'ActionChiraleVariable.py']
outputs = ['verification.json', 'resultats.json', 'gravite-induite.json', 'echelles-induites.json',
           'dynamique-universelle.json', 'perturbations-universelles.json',
           'geometrie-globale.json', 'phase-primordiale.json', 'spectre-primordial.json',
           'cinetique-induite.json', 'energie-noire-effective.json',
           'phase-chirale-induite.json', 'derive-gravitation.json',
           'action-chirale-variable.json', 'predictions_bao.csv']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

reference = {name: sha(root/'reproductibilite'/name) for name in outputs}
with tempfile.TemporaryDirectory(prefix='radial-reproduction-') as name:
    run = Path(name)
    shutil.copytree(root/'reproductibilite', run/'reproductibilite',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in programs:
        p = subprocess.run([sys.executable, str(run/'reproductibilite'/name)], cwd=run,
                           env=os.environ.copy(), capture_output=True, text=True)
        assert p.returncode == 0, (name, p.stderr)
        print('Reproduction:', name, 'OK', flush=True)
    for name in outputs:
        assert sha(run/'reproductibilite'/name) == reference[name], name
source = (root/'lean/Preuve.lean').read_text()
assert not re.search(r'\b(sorry|admit|axiom)\b', source)
lean = json.loads((root/'lean/verification-lean.json').read_text())
registry = json.loads((root/'lean/registre-preuves.json').read_text())
assert lean['exit_code'] == 0 and registry['source_sha256'] == lean['source_sha256']
signatures = re.findall(r'^theorem\s+(\w+)(.*?):=\s*by', source, re.M | re.S)
assert len(signatures) == len(registry['statements']) == 12
for (name, signature), entry in zip(signatures, registry['statements']):
    assert entry['name'] == name and entry['exact_statement'] == 'theorem '+name+signature.rstrip()
for key, name in [('source_sha256', 'Preuve.lean'),
                  ('dependencies_sha256', 'lake-manifest.json'),
                  ('journal_sha256', 'journal-lean.txt')]:
    assert lean[key] == sha(root/'lean'/name), name
report = {'date': '2026-12-01', 'scientific_programs_replayed': len(programs),
          'numerical_outputs_byte_identical': True,
          'scientific_sources_sha256': {name: sha(root/'reproductibilite'/name) for name in programs},
          'shared_model_source_sha256': sha(root/'reproductibilite/modele_scalaire.py'),
          'reference_outputs_sha256': reference,
          'network_downloads_required_by_replay': False,
          'lean_receipt_source_dependencies_and_journal_match': True,
          'lean_recompiled_by_this_script': False,
          'scope': 'Reproduction of declared calculations, not global physical or observational validation'}
(root/'reproductibilite/verification-reproduction.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
