"""Dilatation commune et variable geometrique : fermeture effective conditionnelle.

Toutes les masses sont g_i*rho. F=kappa*rho**2*f(q) est le coefficient
induit localement par le spectre du texte, avec xi_i(q) variables.
Le potentiel U=lambda*rho**4*f**2 et les cinetiques Z sont POSTULES.
Ce programme ne derive pas ces derniers, ni une completion UV ou un rebond.
"""
from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import sympy as sp


def controles_symboliques():
    f, p, z = sp.symbols('f p z', positive=True)
    aa = 6+z/f
    bb = 3*p/f
    dd = z/f+sp.Rational(3, 2)*(p/f)**2
    ell = z/f+3*z*p*p/(2*f*f*(6*f+z))
    assert sp.factor(dd-bb*bb/aa-ell) == 0
    assert sp.factor(bb/aa-3*p/(6*f+z)) == 0
    assert sp.factor(aa*dd-bb*bb-aa*ell) == 0
    weights = [1, -2, 1]
    xis = [(1-f*w)/4 for w in weights]
    induced_weights = [4*(sp.Rational(1, 6)-xi)+sp.Rational(1, 3) for xi in xis]
    assert all(sp.simplify(w-f*t) == 0 for w,t in zip(induced_weights,weights))
    assert sum(induced_weights) == 0
    assert sum(w*x for w,x in zip(induced_weights,[1,2,3])) == 0
    q, eps = sp.symbols('q eps',real=True)
    fq = 1+eps*sp.cos(q)**2
    fp = sp.diff(fq,q)
    lq = ell.subs({f:fq,p:fp})
    uq = -fp/(2*fq)
    beta_y = (sp.diff(uq,q)-uq*sp.diff(lq,q)/(2*lq))/lq
    assert sp.simplify(beta_y.subs(q,0)-eps/z) == 0
    return {'kinetic_diagonalization':'exact',
            'positive_field_metric_for':'kappa>0, Z>0, f>0, rho>0',
            'induced_R_weights':'f(q) * (1,-2,1)',
            'common_mass_scaling':'all m_i = g_i * rho',
            'canonical_coupling_derivative_at_GR':'epsilon / z',
            'induced_kappa':float(sp.log(sp.Rational(27,16))/(16*sp.pi**2)),
            'full_quantum_derivative_action_derived':False}


@dataclass
class FondUniversel:
    q_initial: float = .01
    epsilon: float = .1
    z: float = 1.  # Z/kappa
    mu_m: float = .3
    mu_r: float = 9e-5
    n_initial: float = -18.420680743952367
    rtol: float = 2e-12
    atol: float = 2e-14
    points: int = 5001

    def __post_init__(self):
        if not (self.epsilon>0 and self.z>0 and abs(self.q_initial)<np.pi/2):
            raise ValueError('Parametres hors branche consideree')
        if not (0<self.mu_m<1-self.mu_r and self.mu_r>=0):
            raise ValueError('Densites non admissibles')
        self.v0 = 1-self.mu_m-self.mu_r

    def geometry(self,q):
        f = 1+self.epsilon*np.cos(q)**2
        fp = -self.epsilon*np.sin(2*q)
        fpp = -2*self.epsilon*np.cos(2*q)
        ell = self.z/f+1.5*self.z*fp**2/(f**2*(6*f+self.z))
        ellp = (-self.z*fp/f**2+1.5*self.z*(
            2*fp*fpp/(f**2*(6*f+self.z))
            -fp**2*(2*fp/(f**3*(6*f+self.z))
                      +6*fp/(f**2*(6*f+self.z)**2))))
        u = -fp/(2*f)
        up = -fpp/(2*f)+fp**2/(2*f*f)
        beta = u/np.sqrt(ell)
        beta_y = (up-u*ellp/(2*ell))/ell
        return f,ell,ellp,u,up,beta,beta_y

    def ingredients(self,n,q,v,ln_norm):
        f,ell,ellp,u,up,beta,by = self.geometry(q)
        c = np.exp(ln_norm)/np.sqrt(f)
        m = self.mu_m*np.exp(-3*n)*c
        r = self.mu_r*np.exp(-4*n)
        e2 = (m+r+self.v0)/(1-ell*v*v/6)
        h = -(3*m+4*r)/(2*e2)-ell*v*v/2
        vp = -(3+h)*v-ellp*v*v/(2*ell)-3*u*m/(ell*e2)
        return c,m,r,e2,h,vp

    def integrate(self,ln_norm,dense=False):
        def rhs(n,state):
            q,v,_d = state
            _c,_m,_r,e2,_h,vp = self.ingredients(n,q,v,ln_norm)
            return [v,vp,-np.exp(-n)/np.sqrt(e2)]
        sol = solve_ivp(rhs,[self.n_initial,0.],[self.q_initial,0.,0.],
                        method='DOP853',rtol=self.rtol,atol=self.atol,
                        dense_output=dense,max_step=.1)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol

    @cached_property
    def solution(self):
        # C(today)=1 is a normalization, not an extra force or initial velocity.
        def residual(ln_norm):
            q0 = self.integrate(ln_norm).y[0,-1]
            return ln_norm-.5*np.log(self.geometry(q0)[0])
        norm = brentq(residual,-1e-12,.5*np.log1p(self.epsilon)+1e-12,
                      xtol=2e-14,rtol=2e-14)
        sol = self.integrate(norm,dense=True)
        n = np.linspace(self.n_initial,0.,self.points)
        q,v,distance = sol.sol(n)
        f,ell,ellp,u,up,beta,by = self.geometry(q)
        c,m,r,e2,h,vp = self.ingredients(n,q,v,norm)
        bn = u*v
        bnp = up*v*v+u*vp
        a = c*np.exp(n)
        hj = np.sqrt(e2)*(1+bn)/c
        if (np.max(ell*v*v)>=6 or np.min(hj)<=0 or
            not np.all(np.diff(a)>0)):
            raise RuntimeError('Branche cosmologique non admissible')
        return dict(n=n,q=q,v=v,f=f,ell=ell,u=u,up=up,beta=beta,by=by,
                    c=c,m=m,r=r,e2=e2,h=h,vp=vp,bn=bn,bnp=bnp,a=a,
                    hj=hj,hj0=hj[-1],distance=distance,integration=sol,
                    norm=norm,z=1/a-1)

    def distances(self,redshifts):
        s = self.solution
        dm,dh = [],[]
        for zz in np.atleast_1d(np.asarray(redshifts,dtype=float)):
            if zz<0 or zz>s['z'][0]:
                raise ValueError('Redshift hors domaine')
            if zz == 0:
                n = 0.
            else:
                def residual(nn):
                    q = s['integration'].sol(nn)[0]
                    return nn+s['norm']-.5*np.log(self.geometry(q)[0])+np.log1p(zz)
                n = brentq(residual,self.n_initial,0.,xtol=2e-14,rtol=2e-14)
            q,v,distance = s['integration'].sol(n)
            c,_m,_r,e2,_h,_vp = self.ingredients(n,q,v,s['norm'])
            u = self.geometry(q)[3]
            hj = np.sqrt(e2)*(1+u*v)/c
            dm.append((distance-s['distance'][-1])*s['hj0'])
            dh.append(s['hj0']/hj)
        return np.array(dm),np.array(dh)

    def diagnostics(self):
        s = self.solution
        beta,by = s['beta'][-1],s['by'][-1]
        bn,bnp = s['bn'][-1],s['bnp'][-1]
        beta_n = by*np.sqrt(s['ell'][-1])*s['v'][-1]
        gamma = -4*beta**2/(1+2*beta**2)
        beta_ppn = 2*beta**2*by/(1+2*beta**2)**2
        drift = (2*bn+4*beta*beta_n/(1+2*beta**2))/(1+bn)
        return dict(q_initial=self.q_initial,q_today=float(s['q'][-1]),
                    epsilon=self.epsilon,Z_over_kappa=self.z,
                    mu_m=self.mu_m,mu_r=self.mu_r,
                    scalar_scaling_charge=0,
                    canonical_beta_today=float(beta),
                    canonical_beta_derivative_today=float(by),
                    gamma_minus_one=float(gamma),beta_PPN_minus_one=float(beta_ppn),
                    scalar_to_tensor_force_today=float(2*beta**2),
                    C_initial=float(s['c'][0]),C_today=float(s['c'][-1]),
                    relative_ruler_growth_initial_to_today=float(s['c'][0]-1),
                    ruler_growth_today_per_HJ=float(-bn/(1+bn)),
                    Gcav_drift_today_per_HJ=float(drift),
                    static_Gcav_initial_over_today=float(s['c'][0]**2*
                        (1+2*s['beta'][0]**2)/(1+2*beta**2)),
                    q_deceleration_today=float(-1-(s['h'][-1]+bnp/(1+bn)-bn)/(1+bn)),
                    Cassini_central_2sigma_pass=bool(-2.5e-5<=gamma<=6.7e-5),
                    q_monotone_on_grid=bool(np.all(np.diff(s['q'])<=1e-13)),
                    uniform_scale_charge_zero_is_declared_initial_condition=True,
                    full_observational_validation=False)


def verifier(model):
    s = model.solution
    q,v = s['q'],s['v']
    _f,ell,ellp,u,_up,_b,_by = model.geometry(q)
    # Continuity including kinetic energy with a curved field-space metric.
    mdot = (-3+u*v)*s['m']
    rdot = -4*s['r']
    kinetic = s['e2']*ell*v*v/6
    kdot = s['e2']*(2*s['h']*ell*v*v+ellp*v**3+2*ell*v*s['vp'])/6
    residual = mdot+rdot+kdot+3*s['m']+4*s['r']+6*kinetic
    err = float(np.max(abs(residual)/(s['m']+s['r']+abs(kinetic)+model.v0)))
    assert err<2e-13
    assert np.min(ell)>0 and np.min(6+model.z/s['f'])>0
    # Independent calculus and canonical-variable evolution: the latter has
    # no field-space connection term and does not use ell_prime.
    grid = np.linspace(-1.4,1.4,41)
    geom = model.geometry(grid)
    complex_geom = model.geometry(grid+1e-25j)
    derivative_error = max(float(np.max(abs(np.imag(complex_geom[1])/1e-25-geom[2]))),
                           float(np.max(abs(np.imag(complex_geom[5])/1e-25/
                                            np.sqrt(geom[1])-geom[6]))))
    assert derivative_error<3e-13
    def canonical_rhs(n,state):
        qq,x,_distance = state
        ff,ll,_lp,_u,_up,bb,_by = model.geometry(qq)
        cc = np.exp(s['norm'])/np.sqrt(ff)
        mm = model.mu_m*np.exp(-3*n)*cc
        rr = model.mu_r*np.exp(-4*n)
        ee2 = (mm+rr+model.v0)/(1-x*x/6)
        hh = -(3*mm+4*rr)/(2*ee2)-x*x/2
        return [x/np.sqrt(ll),-(3+hh)*x-3*bb*mm/ee2,
                -np.exp(-n)/np.sqrt(ee2)]
    canonical = solve_ivp(canonical_rhs,[model.n_initial,0.],
                          [model.q_initial,0.,0.],method='DOP853',
                          rtol=model.rtol,atol=model.atol,
                          max_step=.1,dense_output=True)
    assert canonical.success
    canonical_error = float(np.max(abs(canonical.sol(s['n'])[0]-s['q'])))
    assert canonical_error<3e-12
    # Compare every returned distance to independent quadrature over N.
    dm,dh = model.distances([.295,.706,1.321,2.33])
    dense = s['integration'].sol
    independent = []
    for zz in [.295,.706,1.321,2.33]:
        n = brentq(lambda nn:nn+s['norm']-.5*np.log(model.geometry(dense(nn)[0])[0])
                   +np.log1p(zz),model.n_initial,0.,xtol=2e-14,rtol=2e-14)
        def integrand(nn):
            qq,vv,_d = dense(nn)
            e2 = model.ingredients(nn,qq,vv,s['norm'])[3]
            return np.exp(-nn)/np.sqrt(e2)
        independent.append(s['hj0']*quad(integrand,n,0.,epsabs=1e-12,epsrel=1e-12)[0])
    error = float(np.max(abs(dm-independent)))
    assert error<3e-12
    return dict(total_continuity_relative_residual=err,
                distance_independent_N_quadrature_error=error,
                kinetic_metric_derivative_complex_step_error=derivative_error,
                independent_canonical_evolution_field_error=canonical_error,
                minimum_scalar_kinetic_metric=float(np.min(ell)))


def run():
    from Calculs import Z,gr_shape,profile_q,vector_from_distances
    root = Path(__file__).resolve().parent
    reference = json.loads((root/'resultats.json').read_text())['reference_GR']
    mm = reference['mu_m']
    controls = controles_symboliques()
    rows = []
    for qi in [0.,.01,.1,.3]:
        model = FondUniversel(q_initial=qi,mu_m=mm)
        shape = vector_from_distances(*model.distances(Z))
        q_bao,chi2 = profile_q(shape)
        d = model.diagnostics()
        rows.append(dict(**d,Q_BAO=q_bao,chi2_BAO=chi2,
                         delta_chi2_at_reference_mu_m=chi2-reference['chi2'],
                         mu_m_refitted=False,
                         checks=verifier(model)))
    # Exactly q=0 must reduce to the independent GR quadrature.
    gr_model = FondUniversel(q_initial=0.,mu_m=mm)
    gr_vector = vector_from_distances(*gr_model.distances(Z))
    gr_error = float(np.max(abs(gr_vector-gr_shape(mm))))
    assert gr_error<3e-12
    candidate = FondUniversel(q_initial=.01,mu_m=mm)
    refined = FondUniversel(q_initial=.01,mu_m=mm,rtol=2e-13,atol=2e-15)
    refinement = float(np.max(abs(np.concatenate(candidate.distances(Z))-
                                 np.concatenate(refined.distances(Z)))))
    assert refinement<3e-12
    roots = np.roots([1.,1.5,.3])
    result = dict(
        status='conditional effective closure; not a completed emergent cosmology',
        symbolic=controls,
        action='F=kappa*rho^2*f(q), f=1+epsilon*cos(q)^2; Z>0; U=lambda*rho^4*f^2',
        initial_conditions='a_E=1e-8, q=q_initial, q_prime=0, conserved scaling charge=0',
        matter_era_linearized_roots_for_epsilon_over_z_0_1=[float(x) for x in roots],
        reference_GR_distance_error=gr_error,
        candidate_distance_refinement_error=refinement,
        reference_mu_m=mm,benchmarks=rows,
        normalization='Dimensionless evolution depends on Z/kappa; kappa cancels at fixed ratio. The corrected threshold normalization is not a measurement of H0.',
        missing=['quantum derivative action and protection of xi(q)',
                 'thermal trace sources and early hot history',
                 'CMB, SN, BBN, structure and binary-pulsar likelihoods',
                 'origin or bounce and a physical radial origin',
                 'a derivation of the new dimensionless geometric degree of freedom',
                 'a derivation of late vacuum energy'],
        caveat='A positive kinetic metric excludes principal ghosts/gradient instability, not all perturbative/UV or observational problems',
    )
    (root/'dynamique-universelle.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    run()
