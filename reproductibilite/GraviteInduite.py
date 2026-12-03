"""Secteur jouet à une boucle : contre-terme d'Einstein nul à l'arbre.

Utilise les coefficients k_i de Visser, gr-qc/0204062, table 1.
Le signe physique est fixe par W_E=-ln Z et W_E,EH=-F*R/2, cf.
Frolov/Fursaev/Zelnikov hep-th/9607104 eq.2.11. Ce calcul n'est ni une théorie UV complète
ni une dérivation de la cosmologie à partir d'un taux de gonflement.
"""
import json
from pathlib import Path
import sympy as sp
from scipy.integrate import quad
import numpy as np

root=Path(__file__).resolve().parent
mass_squared=[sp.Integer(1),sp.Integer(2),sp.Integer(3)]
xis=[sp.Integer(0),sp.Rational(3,4),sp.Integer(0)]
rows=[]
for m2,xi in zip(mass_squared,xis):
    # Each group: four real scalars and one Dirac fermion with common mass.
    # Fermionic sign is applied to the already spin-summed coefficients.
    rows.append(dict(m2=m2,xi=xi,
                     str_I=sp.Integer(4)-4,
                     str_k1=4*(sp.Rational(1,6)-xi)-(-sp.Rational(1,3)),
                     str_k2=4*sp.Rational(1,120)-(-sp.Rational(1,20)),
                     str_k4=4*(1-6*xi)**2/72))
supertraces={
    'str_I':sum(r['str_I'] for r in rows),
    'str_m2':sum(r['str_I']*r['m2'] for r in rows),
    'str_m4':sum(r['str_I']*r['m2']**2 for r in rows),
    'str_k1':sum(r['str_k1'] for r in rows),
    'str_k1_m2':sum(r['str_k1']*r['m2'] for r in rows),
    'str_k2':sum(r['str_k2'] for r in rows),
    'str_k4':sum(r['str_k4'] for r in rows),
}
assert all(supertraces[k]==0 for k in ['str_I','str_m2','str_m4',
                                      'str_k1','str_k1_m2'])
weighted_log=sum(r['str_k1']*r['m2']*sp.log(r['m2']) for r in rows)
assert sp.simplify(sp.expand_log(weighted_log-sp.log(sp.Rational(27,16)),
                               force=True))==0
# The proper-time integrand is exp(-s)*(1-exp(-s))^2/s^2 > 0.
# This independently fixes the sign in W_E,R=-I*rho^2*R/(32*pi^2).
proper_time=quad(lambda ss:np.exp(-ss)*(-np.expm1(-ss))**2/ss**2,
                 0.,np.inf,epsabs=2e-13,epsrel=2e-13)[0]
assert abs(proper_time-float(weighted_log))<2e-13
coefficient=sp.log(sp.Rational(27,16))/(16*sp.pi**2)
# Explicit scaling identity for common m_i^2 -> C^2 m_i^2 and fixed mu.
C=sp.symbols('C',positive=True)
scaled_log=sum(r['str_k1']*(C**2*r['m2'])*sp.log(C**2*r['m2']) for r in rows)
assert sp.simplify(sp.expand_log(scaled_log-C**2*weighted_log,force=True))==0
result={
    'convention':'W_E=-ln Z; W_E,EH=-M_ind^2*R/2; FFZ 1996 eq.2.11; Visser table 1',
    'matter_spectrum':'3 groups, each 4 real scalars + 1 Dirac; group masses degenerate',
    'group_masses_squared_in_units_mu2':[str(x) for x in mass_squared],
    'scalar_nonminimal_couplings':[str(x) for x in xis],
    'group_str_k1':[str(r['str_k1']) for r in rows],
    'supertraces':{k:str(v) for k,v in supertraces.items()},
    'weighted_log':str(weighted_log),
    'inverse_G_induced':'C^2 * mu^2 * log(27/16)/(2*pi)',
    'reduced_M_induced_squared':'C^2 * mu^2 * log(27/16)/(16*pi^2)',
    'proper_time_integral_positive':proper_time,
    'proper_time_integral_error':abs(proper_time-float(weighted_log)),
    'M2_coefficient':float(coefficient),
    'mu_over_M_reduced_at_C1':float(1/sp.sqrt(coefficient)),
    'common_scale_changes_dimensionless_Gm2':False,
    'one_loop_vacuum_energy_for_exact_degenerate_groups':0,
    'all_curvature_couplings_finite_without_counterterms':False,
    'limitations':[
        'Nonzero str_k2 and str_k4 require curvature-squared renormalization',
        'Exact boson/fermion mass degeneracy and xi choices have no symmetry proof here',
        'No control of higher loops or quantum metric strong coupling',
        'mu exceeds the resulting reduced Planck scale for one copy',
        'No acceleration from the cancelled vacuum term: V0 still unexplained',
        'Derivative terms for space/time varying C have not been computed',
        'C is treated as constant in the threshold calculation, or adiabatically at leading derivative order',
        'This is not yet a microscopic derivation of the tested scalar-tensor action',
    ],
}
(root/'gravite-induite.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
