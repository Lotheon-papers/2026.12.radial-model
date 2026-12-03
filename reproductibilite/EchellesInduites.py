"""Transformation de cadre d'un secteur induit à une ou deux échelles.

Le choix Z constant positif et la stabilisation de Xg sont des hypothèses
de contrôle, pas des résultats du calcul de seuil à une boucle.
"""
import json
from pathlib import Path
import sympy as sp

Xd,Xg,kappa,Z,M,g=sp.symbols('Xd Xg kappa Z M g',positive=True)
F1=kappa*Xd**2
m1=sp.simplify(g*Xd*M/sp.sqrt(F1))
kinetic1=sp.simplify(M**2*(Z/F1+sp.Rational(3,2)*(sp.diff(F1,Xd)/F1)**2))
assert sp.diff(m1,Xd)==0
assert sp.simplify(kinetic1-M**2*(Z/kappa+6)/Xd**2)==0
F2=kappa*(Xd**2+Xg**2)
m2=g*Xd*M/sp.sqrt(F2)
kinetic2=M**2*(Z/F2+sp.Rational(3,2)*(sp.diff(F2,Xd)/F2)**2)
beta2=sp.simplify(M**2*sp.diff(sp.log(m2),Xd)**2/kinetic2)
expected=Xg**4/(Xd**2*((Z/kappa)*(Xd**2+Xg**2)+6*Xd**2))
assert sp.simplify(beta2-expected)==0
example=float(sp.sqrt(beta2.subs({Xg:1,Xd:50,Z:1,kappa:1})))
result={
    'one_scale':{'F':'kappa * Xd^2','matter_masses':'g_i * Xd',
                 'Einstein_masses':str(m1),
                 'canonical_kinetic_coefficient':str(kinetic1),
                 'Einstein_scalar_matter_coupling':0,
                 'inference':'Exact common scaling does not yield the nonzero beta of the benchmark'},
    'two_scales':{'F':'kappa * (Xd^2 + Xg^2)',
                  'assumptions':['Xg held fixed by a not-yet-built stabilization sector',
                                 'Z constant and positive, not derived here',
                                 'Ordinary matter masses scale with Xd; gravitational reference sector differs'],
                  'canonical_beta_squared':str(beta2),
                  'example_Xd_over_Xg':50,'example_Z_over_kappa':1,
                  'example_beta':example,
                  'same_theory_as_constant_beta_cosmology':False,
                  'requires_new_background_perturbation_and_observation_calculations':True},
}
root=Path(__file__).resolve().parent
(root/'echelles-induites.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
