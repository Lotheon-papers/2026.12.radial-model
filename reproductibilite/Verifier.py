"""Contrôles ciblés : géométrie, conservation, GR-limite et convergence.

Ces contrôles n'évaluent pas l'objectif entier ni un secteur d'émergence de gravité.
"""
import json
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad

from modele_scalaire import FondScalaire


ROOT = Path(__file__).resolve().parent


def controles_symboliques():
    t, r = sp.symbols('t r', real=True)
    h = sp.Function('H')(t)
    metric = sp.Matrix([[-1+h*h*r*r, -h*r], [-h*r, 1]])
    inverse = sp.simplify(metric.inv())
    u = sp.Matrix([1,h*r])
    coordinates = [t,r]
    acceleration = []
    for mu in range(2):
        value = sum(u[a]*sp.diff(u[mu], coordinates[a]) for a in range(2))
        for a in range(2):
            for b in range(2):
                gamma = sum(inverse[mu,d]*(sp.diff(metric[d,b],coordinates[a])
                           +sp.diff(metric[d,a],coordinates[b])
                           -sp.diff(metric[a,b],coordinates[d]))/2
                           for d in range(2))
                value += gamma*u[a]*u[b]
        acceleration.append(sp.simplify(value))
    assert sp.simplify((u.T*metric*u)[0]+1) == 0
    assert acceleration == [0,0]
    # Exact conformal transformation of cosmic acceleration.
    c = sp.Function('C')(t)
    a = sp.Function('a')(t)
    aj = c*a
    hj = sp.diff(aj,t)/(c*aj)
    accel = sp.simplify(sp.diff(hj,t)/c+hj**2)
    expected = (sp.diff(a,t,2)/a + sp.diff(c,t,2)/c
                +sp.diff(c,t)*sp.diff(a,t)/(c*a)
                -(sp.diff(c,t)/c)**2)/c**2
    assert sp.simplify(accel-expected) == 0
    return {'radial_metric_norm': '-1', 'radial_geodesic_acceleration': ['0','0'],
            'conformal_acceleration_identity': True}


def controle_fond():
    gr = FondScalaire(beta=0)
    test_z = np.array([0.0,0.295,0.51,0.706,0.934,1.321,1.484,2.33,10.])
    dm, dh = gr.distances(test_z)
    def e(z):
        return np.sqrt(gr.mu_m*(1+z)**3+gr.mu_r*(1+z)**4+gr.v0)
    exact_dm = np.array([quad(lambda zz:1/e(zz),0,z,
                             epsabs=1e-11,epsrel=1e-11)[0] for z in test_z])
    dm_err = float(np.max(abs(dm-exact_dm)))
    dh_err = float(np.max(abs(dh-1/e(test_z))))
    assert dm_err < 3e-7 and dh_err < 3e-7
    assert np.max(abs(gr.solution['y'])) < 1e-10
    scalar = FondScalaire(beta=1e-4)
    fine = FondScalaire(beta=1e-4,points=10001,rtol=2e-13,atol=2e-15)
    s = scalar.solution
    # Friedmann constraint and total continuity, with interaction cancelled.
    lhs = s['e2']
    rhs = s['matter']+s['radiation']+scalar.v0+s['e2']*s['x']**2/6
    constraint = float(np.max(abs(lhs-rhs)/lhs))
    matter_prime = (-3+scalar.beta*s['x'])*s['matter']
    scalar_prime = (s['e2']*s['hp']*s['x']**2
                    +s['e2']*s['x']*s['xp'])/3
    total_prime = matter_prime -4*s['radiation'] +scalar_prime
    enthalpy = s['matter']+4*s['radiation']/3+s['e2']*s['x']**2/3
    continuity = float(np.max(abs(total_prime+3*enthalpy)/lhs))
    assert constraint < 1e-13 and continuity < 1e-12
    dm_s, dh_s = scalar.distances(test_z)
    dm_f, dh_f = fine.distances(test_z)
    convergence = float(max(np.max(abs(dm_s-dm_f)),np.max(abs(dh_s-dh_f))))
    assert convergence < 3e-7
    assert abs(s['y'][-1]) < 1e-9
    assert np.all(s['x'] <= 1e-12)  # declared initial conditions + positive dust
    return {'GR_absolute_distance_error':dm_err,'GR_absolute_inverse_H_error':dh_err,
            'Friedmann_relative_residual':constraint,
            'total_continuity_relative_residual':continuity,
            'refinement_absolute_distance_change':convergence,
            'candidate_diagnostics':scalar.diagnostics()}


if __name__ == '__main__':
    result = {'symbolic':controles_symboliques(),'numerical':controle_fond(),
              'scope':'Internal checks, not global observational validation'}
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
