"""Compacite FLRW, anisotropie Bianchi I et limites de l'origine.

La compacite est purement geometrique. Le modele Bianchi I conserve l'action
effective precedente et suppose une contrainte anisotrope materielle nulle.
Le calcul de temperature est celui de photons tests emis isotropiquement sur
une hypersurface: aucune vraisemblance Planck ni histoire de recombinaison.
"""
from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import sympy as sp

from DynamiqueUniverselle import FondUniversel


def controles_symboliques():
    a,ad,chi=sp.symbols('a ad chi',positive=True)
    add=sp.symbols('add',real=True)
    compactness=1-(-ad**2*chi**2+1)
    growth=sp.diff(compactness,ad)*add/compactness/(ad/a)
    assert sp.simplify(growth-2*a*add/ad**2)==0
    om,orr,ok,ov,os=sp.symbols('om orr ok ov os',nonnegative=True)
    h=-sp.Rational(3,2)*om-2*orr-3*ok-3*os
    frac=-6-2*h
    assert sp.expand((frac+3*om+2*orr+6*ov).subs(os,1-om-orr-ok-ov))==0
    return {'comoving_compactness_growth':'dln U/dln a_J=-2*q_deceleration',
            'shear_fraction_growth':'(Sigma_E^2)_N=-(3 Omega_m+2 Omega_r+6 Omega_V)*Sigma_E^2',
            'hypotheses':'Flat FLRW for U; Bianchi I and isotropic stresses for shear; positive densities',
            'universal_monotone_well_explaining_isotropy_proved':False}


def compacite_isotrope(mu_m,qi):
    model=FondUniversel(q_initial=qi,mu_m=mu_m)
    s=model.solution
    def at(n):
        q,v,_d=s['integration'].sol(n)
        f,ell,lp,u,up,beta,by=model.geometry(q)
        c,m,r,e2,h,vp=model.ingredients(n,q,v,s['norm'])
        bn=u*v
        bnp=up*v*v+u*vp
        hj=np.sqrt(e2)*(1+bn)/c
        qdec=-1-(h+bnp/(1+bn)-bn)/(1+bn)
        aj=c*np.exp(n)
        return aj,hj,qdec
    nt=brentq(lambda n:at(n)[2],-3.,0.,xtol=2e-13,rtol=2e-13)
    rows=[]
    for z in [1e6,1100.,10.,1.,.5,0.]:
        n=brentq(lambda n:np.log(at(n)[0])+np.log1p(z),model.n_initial,0.,
                 xtol=2e-13,rtol=2e-13) if z else 0.
        aj,hj,qdec=at(n)
        rows.append(dict(redshift_J=z,q_deceleration=float(qdec),
                         U_on_comoving_sphere_with_U_today_1=float((aj*hj/s['hj0'])**2),
                         dln_U_dln_aJ=float(-2*qdec)))
    ajt,hjt,_qt=at(nt)
    assert rows[0]['dln_U_dln_aJ']<0 and rows[-1]['dln_U_dln_aJ']>0
    return dict(q_initial=qi,transition_redshift_J=float(1/ajt-1),
                minimum_U_on_same_sphere=float((ajt*hjt/s['hj0'])**2),
                continuous_monotone_growth_over_entire_calculated_history=False,
                samples=rows)


@dataclass
class FondBianchi:
    mu_m: float=.3
    q_initial: float=.01
    d: float=1e-12  # b_dot(today)/H_*, a_E(today)=1
    n_final: float=3.
    rtol: float=2e-12
    atol: float=2e-14

    def __post_init__(self):
        self.kernel=FondUniversel(mu_m=self.mu_m,q_initial=self.q_initial)
        self.n_initial=self.kernel.n_initial

    def ingredients(self,n,q,v,norm):
        f,ell,lp,u,up,beta,by=self.kernel.geometry(q)
        c=np.exp(norm)/np.sqrt(f)
        m=self.mu_m*np.exp(-3*n)*c
        r=self.kernel.mu_r*np.exp(-4*n)
        shear=self.d**2*np.exp(-6*n)
        e2=(m+r+self.kernel.v0+shear)/(1-ell*v*v/6)
        h=-(3*m+4*r)/(2*e2)-ell*v*v/2-3*shear/e2
        vp=-(3+h)*v-lp*v*v/(2*ell)-3*u*m/(ell*e2)
        return c,m,r,shear,e2,h,vp

    def integrate(self,norm,n_final,dense=False):
        def rhs(n,state):
            q,v,b,t=state
            c,m,r,ss,e2,h,vp=self.ingredients(n,q,v,norm)
            return [v,vp,self.d*np.exp(-3*n)/np.sqrt(e2),1/np.sqrt(e2)]
        sol=solve_ivp(rhs,[self.n_initial,n_final],[self.q_initial,0.,0.,0.],
                      method='DOP853',rtol=self.rtol,atol=self.atol,
                      max_step=.08,dense_output=dense)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol

    @cached_property
    def solution(self):
        def residual(norm):
            q0=self.integrate(norm,0.).y[0,-1]
            return norm-.5*np.log(self.kernel.geometry(q0)[0])
        norm=brentq(residual,-1e-12,.5*np.log1p(self.kernel.epsilon)+1e-12,
                    xtol=2e-14,rtol=2e-14)
        sol=self.integrate(norm,self.n_final,dense=True)
        return {'norm':norm,'integration':sol}

    def at(self,n):
        q,v,b,t=self.solution['integration'].sol(n)
        f,ell,lp,u,up,beta,by=self.kernel.geometry(q)
        c,m,r,ss,e2,h,vp=self.ingredients(n,q,v,self.solution['norm'])
        bn=u*v
        bnp=up*v*v+u*vp
        return dict(q=q,v=v,b=b,t=t,c=c,m=m,r=r,ss=ss,e2=e2,h=h,vp=vp,
                    ell=ell,lp=lp,u=u,bn=bn,bnp=bnp,aJ=c*np.exp(n),
                    hj=np.sqrt(e2)*(1+bn)/c,
                    sigma_fraction_E=ss/e2,
                    sigma_fraction_J=ss/e2/(1+bn)**2,
                    shear_growth_E=-6-2*h,
                    shear_growth_J=(-6-2*h-2*bnp/(1+bn))/(1+bn))

    def photons_tests(self,zbar=1100.):
        # zbar labels the mean a_J of the emitting hypersurface, not the
        # direction-dependent measured redshift of every photon.
        ni=brentq(lambda n:np.log(self.at(n)['aJ'])+np.log1p(zbar),
                  self.n_initial,0.,xtol=2e-13,rtol=2e-13)
        integral=quad(lambda n:np.exp(-3*n)/np.sqrt(self.at(n)['e2']),ni,0.,
                      epsabs=1e-6,epsrel=2e-12)[0]
        db=self.d*integral
        # LRS axes: b_i=(2b,-b,-b); exact direction-dependent redshift.
        def temp_minus_one(mu):
            inside=mu*mu*np.expm1(4*db)+(1-mu*mu)*np.expm1(-2*db)
            return np.expm1(-.5*np.log1p(inside))
        mean=quad(temp_minus_one,-1.,1.,epsabs=1e-18,epsrel=2e-11)[0]/2
        variance=quad(lambda mu:((temp_minus_one(mu)-mean)/(1+mean))**2,
                      -1.,1.,epsabs=1e-32,epsrel=2e-11)[0]/2
        b_state=self.at(0.)['b']-self.at(ni)['b']
        assert abs(b_state-db)<3e-12
        return dict(mean_emission_redshift_label=zbar,integrated_b=float(db),
                    temperature_rms_anisotropy=float(np.sqrt(variance)),
                    weak_shear_rms_approximation=float(2*abs(db)/np.sqrt(5)),
                    b_independent_quadrature_absolute_error=float(abs(b_state-db)),
                    emission_shear_fraction_E=float(self.at(ni)['sigma_fraction_E']),
                    photon_backreaction_included=False,observational_likelihood=False)

    def controls(self):
        ns=np.linspace(self.n_initial,self.n_final,1601)
        v=[self.at(n) for n in ns]
        continuity=[]
        fractions=[]
        for b in v:
            kinetic=b['e2']*b['ell']*b['v']**2/6
            kp=b['e2']*(2*b['h']*b['ell']*b['v']**2+
                         b['lp']*b['v']**3+2*b['ell']*b['v']*b['vp'])/6
            residual=(-3+b['u']*b['v'])*b['m']-4*b['r']+kp-6*b['ss']
            residual+=3*b['m']+4*b['r']+6*kinetic+6*b['ss']
            continuity.append(abs(residual)/(b['m']+b['r']+kinetic+b['ss']+self.kernel.v0))
            expected=-(3*b['m']+2*b['r']+6*self.kernel.v0)/b['e2']
            fractions.append(abs(b['shear_growth_E']-expected))
        assert max(continuity)<3e-13 and max(fractions)<3e-13
        assert min(b['e2']-self.kernel.v0 for b in v)>=0
        assert min(1+b['bn'] for b in v)>0
        now=self.at(0.)
        log_bound=[-6*n+6*np.sqrt(self.kernel.v0)*(self.at(n)['t']-now['t'])
                   for n in np.linspace(0.,self.n_final,101)]
        assert max(log_bound)<3e-12
        return dict(total_continuity_relative_residual=float(max(continuity)),
                    shear_fraction_evolution_identity_error=float(max(fractions)),
                    future_exponential_shear_bound_satisfied=True,
                    future_bound_largest_log_ratio=float(max(log_bound)),
                    minimum_one_plus_conformal_H_shift=float(min(1+b['bn'] for b in v)))

    def diagnostics(self):
        initial,now,future=self.at(self.n_initial),self.at(0.),self.at(self.n_final)
        return dict(d=self.d,q_initial=self.q_initial,
                    initial_shear_fraction_E=float(initial['sigma_fraction_E']),
                    today_shear_fraction_E=float(now['sigma_fraction_E']),
                    future_shear_fraction_E=float(future['sigma_fraction_E']),
                    future_mean_E_scale_factor=float(np.exp(self.n_final)),
                    q_today=float(now['q']),
                    photons_tests=self.photons_tests(),controls=self.controls())


def run():
    root=Path(__file__).resolve().parent
    mm=json.loads((root/'resultats.json').read_text())['reference_GR']['mu_m']
    symbolic=controles_symboliques()
    # Independent quadrature for the GR anisotropic solution with q_g=0.
    gr=FondBianchi(mu_m=mm,q_initial=0.,d=1e-10)
    def exact_gr_e2(n):
        return mm*np.exp(-3*n)+gr.kernel.mu_r*np.exp(-4*n)+gr.kernel.v0+gr.d**2*np.exp(-6*n)
    b_exact=quad(lambda n:gr.d*np.exp(-3*n)/np.sqrt(exact_gr_e2(n)),
                 gr.n_initial,0.,epsabs=2e-13,epsrel=2e-13)[0]
    t_exact=quad(lambda n:1/np.sqrt(exact_gr_e2(n)),gr.n_initial,0.,
                 epsabs=2e-13,epsrel=2e-13)[0]
    b_error=abs(gr.at(0.)['b']-b_exact)
    t_error=abs(gr.at(0.)['t']-t_exact)
    assert b_error<3e-11 and t_error<3e-11
    # Zero-shear limit must match the earlier isotropic calculation.
    iso=FondUniversel(mu_m=mm)
    zero=FondBianchi(mu_m=mm,d=0.)
    zero_error=max(abs(zero.at(n)['q']-iso.solution['integration'].sol(n)[0])
                   for n in np.linspace(iso.n_initial,0.,101))
    assert zero_error<3e-11
    rows=[FondBianchi(mu_m=mm,d=d).diagnostics() for d in [0.,1e-14,1e-12,1e-10,-1e-10]]
    # Calibrations are demonstrative budgets, not posterior constraints.
    budget=1e-5
    scale=brentq(lambda u:FondBianchi(mu_m=mm,d=u*1e-10).photons_tests()['temperature_rms_anisotropy']
                 -budget,0.,10.,xtol=2e-10,rtol=2e-12)
    cmb_d=scale*1e-10
    cmb=FondBianchi(mu_m=mm,d=cmb_d)
    scale_early=brentq(lambda u:FondBianchi(mu_m=mm,d=u*1e-11).at(
                          FondUniversel().n_initial)['sigma_fraction_E']-.01,
                       0.,10.,xtol=2e-10,rtol=2e-12)
    weak=FondBianchi(mu_m=mm,d=1e-12)
    refined=FondBianchi(mu_m=mm,d=1e-12,rtol=2e-13,atol=2e-15)
    change=abs(weak.photons_tests()['integrated_b']/refined.photons_tests()['integrated_b']-1)
    assert change<3e-9
    kernel=FondUniversel()
    q_grid=np.linspace(-np.pi/2,np.pi/2,10001)
    max_beta=float(np.max(abs(kernel.geometry(q_grid)[5])))
    analytic_beta_bound=kernel.epsilon/(2*np.sqrt(kernel.z))
    conformal_H_bound=kernel.epsilon*np.sqrt(3/(2*kernel.z))
    assert max_beta<=analytic_beta_bound and conformal_H_bound<1
    result=dict(status='geometric and homogeneous dynamical checks; not a full observational cosmology',
                symbolic=symbolic,
                independent_controls=dict(GR_anisotropic_b_absolute_error=float(b_error),
                    GR_anisotropic_time_absolute_error=float(t_error),
                    zero_shear_limit_field_absolute_error=float(zero_error)),
                compactness=[compacite_isotrope(mm,qi) for qi in [0.,.01]],
                bianchi_I=rows,
                demonstrative_temperature_budget=dict(rms=budget,d=float(cmb_d),
                    initial_shear_fraction_at_that_d=float(cmb.at(cmb.n_initial)['sigma_fraction_E']),
                    not_a_Planck_confidence_limit=True),
                demonstrative_initial_shear_budget=dict(fraction=.01,a_E=1e-8,d=float(scale_early*1e-11),
                    not_a_BBN_constraint=True),
                weak_integrated_shear_refinement_relative_change=float(change),
                no_homogeneous_flat_bounce=dict(epsilon=kernel.epsilon,Z_over_kappa=kernel.z,
                    global_abs_beta_upper_bound=float(analytic_beta_bound),
                    numerical_max_abs_beta=max_beta,
                    abs_B_N_strict_upper_bound=float(conformal_H_bound),
                    inference='H_J has the sign of H_E; positive V fixes that sign on each flat homogeneous branch',
                    excluded_scope='Regular homogeneous flat bounce within this two-derivative parameter choice',
                    not_excluded=['spatially closed phases','different early action','inhomogeneous white-hole completions']),
                missing=['dynamical origin of the radiation bath and isotropic emission',
                         'inhomogeneous smoothing and real neutrino anisotropic stress',
                         'CMB temperature/polarization likelihood and stochastic primordial quadrupole',
                         'microscopic and primordial completion of P1/P6/P7'],
                full_goal_achieved=False)
    (root/'geometrie-globale.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
