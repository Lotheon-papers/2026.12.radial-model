"""Rejeu Lean avec binaire explicite et dépendances compilées en lecture seule.

Exemple : python3 reproductibilite/VerifierLean.py --lean /chemin/lean
--dependency-cache /chemin/vers/.lake
Sans options : utilise lean dans PATH et le .lake du nouveau projet.
Le script ne lance pas Lake et n'écrit pas dans le cache de dépendances.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess

p=argparse.ArgumentParser()
p.add_argument('--lean',default=shutil.which('lean'))
p.add_argument('--dependency-cache',type=Path,
               default=Path(__file__).resolve().parents[1]/'lean/.lake')
a=p.parse_args()
if not a.lean:
    p.error('Binaire Lean 4.19.0 absent ; fournir --lean')
root=Path(__file__).resolve().parents[1]
cache=a.dependency_cache.resolve()
paths=[cache/'build/lib/lean']+list((cache/'packages').glob('*/.lake/build/lib/lean'))
env=os.environ.copy()
env['LEAN_PATH']=':'.join(str(p) for p in paths if p.exists())
version=subprocess.check_output([a.lean,'--version'],text=True).strip()
if '4.19.0' not in version:
    raise SystemExit('Version Lean incompatible : '+version)
r=subprocess.run([a.lean,'lean/Preuve.lean'],cwd=root,env=env,
                 capture_output=True,text=True)
text=version+'\n'+r.stdout+r.stderr
(root/'lean/journal-lean.txt').write_text(text)
report={'version':version,'exit_code':r.returncode,
        'source_sha256':hashlib.sha256((root/'lean/Preuve.lean').read_bytes()).hexdigest(),
        'dependencies_sha256':hashlib.sha256((root/'lean/lake-manifest.json').read_bytes()).hexdigest(),
        'journal_sha256':hashlib.sha256((root/'lean/journal-lean.txt').read_bytes()).hexdigest(),
        'checked_file':'lean/Preuve.lean',
        'scope':str(len(re.findall(r'^theorem ',(root/'lean/Preuve.lean').read_text(),re.M)))+' algebraic statements, not complete physics or observational validation'}
(root/'lean/verification-lean.json').write_text(json.dumps(report,indent=2)+'\n')
print(text,end='')
raise SystemExit(r.returncode)
