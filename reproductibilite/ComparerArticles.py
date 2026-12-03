"""Compare les structures, formules, tableaux et nombres des deux sources.

Ce contrôle mécanique accompagne la traduction relue. Il ne certifie pas
à lui seul l'équivalence sémantique de toutes les phrases.
"""
from datetime import date
import hashlib
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
fr = (root / 'fr/article.tex').read_text()
en = (root / 'en/article.tex').read_text()


def numbers(source):
    return re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?', source)


assert numbers(fr) == numbers(en), 'Numerical tokens differ between the sources'
pattern = r'\\begin\{align\*\}\n(.*?)\\end\{align\*\}'
fmath = re.findall(pattern, fr, re.S)
emath = re.findall(pattern, en, re.S)
assert len(fmath) == len(emath) == 107
assert fmath == emath, 'Displayed mathematical expressions differ'
tags = re.findall(r'\\tag\{([^}]+)\}', fr)
assert len(tags) == len(set(tags)), 'Duplicated equation labels'
assert tags == re.findall(r'\\tag\{([^}]+)\}', en)
pattern = r'\\begin\{tabularx\}.*?\\midrule\n(.*?)\\bottomrule'
ftables = re.findall(pattern, fr, re.S)
etables = re.findall(pattern, en, re.S)
assert len(ftables) == len(etables) == 13
for i, (f, e) in enumerate(zip(ftables, etables)):
    assert f.replace('non défini', 'undefined') == e, ('table rows', i)
fsections = re.findall(r'\\(?:sub)?section\*\{(\d+(?:\.\d+|\.)) ', fr)
esections = re.findall(r'\\(?:sub)?section\*\{(\d+(?:\.\d+|\.)) ', en)
assert fsections == esections
for source in [fr, en]:
    sections = re.findall(r'\\section\*\{(\d+)\. ', source)
    assert sections == [str(i) for i in range(1, 16)]
    references = re.findall(r'^\[(\d+)\] ', source, re.M)
    assert references == [str(i) for i in range(1, 35)]
    assert ';' not in source
    assert '2611.34924' not in source and 'Chandrasekaran' not in source
    assert 'discussion et révision' not in source
    assert 'discussion and revision' not in source
    assert r'\usepackage[none]{hyphenat}' in source
    assert r'\hyphenpenalty=10000' in source
    assert r'\exhyphenpenalty=10000' in source
    assert 'breakanywhere=true' not in source
    assert r'\textasciicircum{}' not in source
    for name in ['Preuve.lean', 'journal-lean.txt', 'lean-toolchain']:
        assert '../lean/' + name in source
    for name in ['Preuve.lean', 'journal-lean.txt']:
        assert ';' not in (root / 'lean' / name).read_text()
assert re.findall(r'\[(\d+(?:,\d+)*)\]', fr) == re.findall(r'\[(\d+(?:,\d+)*)\]', en)
for path in root.rglob('README*'):
    assert ';' not in path.read_text(), str(path)
build_suffixes = ('.aux', '.log', '.out', '.toc', '.xdv', '.fls', '.fdb_latexmk', '.synctex.gz')
for lang in ['fr', 'en']:
    published = [p.name for p in (root / lang).iterdir()
                 if p.is_file() and not p.name.endswith(build_suffixes)]
    assert sorted(published) == ['article.pdf', 'article.tex']
report = {
    'date': date.today().isoformat(),
    'source_languages': ['fr', 'en'],
    'sources_sha256': {lang: hashlib.sha256((root / lang / 'article.tex').read_bytes()).hexdigest()
                       for lang in ['fr', 'en']},
    'numbered_sections_and_subsections': len(fsections),
    'matching_math_display_blocks': len(fmath),
    'matching_equation_labels': len(tags),
    'matching_numerical_tables': len(ftables),
    'all_source_numeric_tokens_equal_in_order': True,
    'citation_sequences_equal': True,
    'bibliographic_entries': 34,
    'shared_Lean_sources': True,
    'no_semicolons_in_articles_readmes_and_printed_Lean_material': True,
    'word_hyphenation_disabled': True,
    'obsolete_section_and_unused_reference_removed': True,
    'only_article_tex_and_pdf_in_language_directories': True,
    'scope': 'Mechanical bilingual and typesetting consistency, not a proof of translation or physics',
}
(root / 'reproductibilite/verification-bilingue.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
