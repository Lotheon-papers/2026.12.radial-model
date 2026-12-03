"""Perturbations lineaires de la fermeture effective universelle.

Poussiere unique + rayonnement PARFAIT, sans neutrinos libres, recombinaison,
baryons distincts ou vraisemblance de structures. Ce n'est pas un code CMB.
Le potentiel scalaire Einstein est constant; la charge de sigma est nulle.
Les primes numeriques sont d/dN_E. k est exprime en unites H_J0 (c=1).
"""
from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import sympy as sp

from DynamiqueUniverselle import FondUniversel


def controle_symbolique():
    # Constraint propagation follows from the declared linear equations and
    # background evolution, independently of any numerical mode integration.
    phi,dn,tm,dr,tr,dy,w,om,orr,x,b,by,k2,h=sp.symbols(
        'phi dn tm dr tr dy w om orr x b by k2 h')
    pp=-phi+(3*om*tm+4*orr*tr)/(2*k2)+x*dy/2
    variables=[phi,dn,tm,dr,tr,dy,w,om,orr,x,b,k2]
    rhs=[pp,-tm+3*pp,-(2+h+b*x)*tm+k2*(phi+b*dy),
         -4*tr/3+4*pp,-(1+h)*tr+k2*(dr/4+phi),w,
         -(3+h)*w-(k2+3*om*(by+b*b))*dy+4*x*pp-3*b*om*(dn+2*phi),
         (-3+b*x-2*h)*om,(-4-2*h)*orr,-(3+h)*x-3*b*om,
         by*x,-2*(1+h)*k2]
    constraint=k2*phi+3*(pp+phi)+(3*om*(dn+b*dy)+3*orr*dr+x*w-x*x*phi)/2
    derivative=sum(sp.diff(constraint,a)*r for a,r in zip(variables,rhs))
    identity=sp.factor((derivative+(3+2*h)*constraint).subs(
        h,-sp.Rational(3,2)*om-2*orr-x*x/2))
    assert identity==0
    return {'Einstein_00_constraint_transport':'C_00_prime=-(3+2h)*C_00',
            'background_equations_are_assumptions_of_identity':True,
            'observational_claim':False}


class FondPerturbations:
    def __init__(self,model):
        self.model=model
        self.solution=model.solution
        self.n_initial=model.n_initial
        self.hj0=self.solution['hj0']

    def at(self,n):
        q,v,_d=self.solution['integration'].sol(n)
        f,ell,ellp,u,up,beta,by=self.model.geometry(q)
        c,m,r,e2,h,vp=self.model.ingredients(n,q,v,self.solution['norm'])
        x=np.sqrt(ell)*v
        om,orr=m/e2,r/e2
        xp=-(3+h)*x-3*beta*om
        bn=beta*x
        bnp=by*x*x+beta*xp
        aa=6+self.model.z/f
        # A_N/A with sigma=ln(rho/rho*)+ln(6f+zeta)/2.
        aa_n_over_aa=2*self.model.z*u*v/(f*aa)
        return dict(e2=e2,h=h,om=om,orr=orr,x=x,xp=xp,beta=beta,by=by,
                    c=c,bn=bn,bnp=bnp,A=aa,A_n_over_A=aa_n_over_aa)


class FondAnalytique:
    """Independent exact one-fluid Einstein backgrounds, used only for checks."""
    def __init__(self,kind):
        self.kind=kind
        self.n_initial=-8.
        self.hj0=1.

    def at(self,n):
        radiation=self.kind=='radiation'
        return dict(e2=np.exp((-4 if radiation else -3)*n),
                    h=-2. if radiation else -1.5,
                    om=0. if radiation else 1.,orr=1. if radiation else 0.,
                    x=0.,xp=0.,beta=0.,by=0.,c=1.,bn=0.,bnp=0.,
                    A=7.,A_n_over_A=0.)


@dataclass
class ModesLineaires:
    background: object
    k_sur_HJ0: float=30.
    amplitude: float=1e-8
    rtol: float=2e-10
    atol: float=2e-19

    def __post_init__(self):
        if self.k_sur_HJ0<=0:
            raise ValueError('k>0 requis pour les contraintes scalaires')
        self.k=self.k_sur_HJ0*self.background.hj0

    def coefficients(self,n):
        b=self.background.at(n)
        b['K2']=self.k**2*np.exp(-2*n)/b['e2']
        return b

    def initial(self,phi=None,phi_prime=0.):
        b=self.coefficients(self.background.n_initial)
        if phi is None:
            phi=self.amplitude
        # A common infinitesimal time shift: delta_n=-3T, delta_r=-4T,
        # delta_y=x*T. Constraint 00 fixes T and constraint 0i fixes velocity.
        denom=-9*b['om']+3*b['beta']*b['x']*b['om']-12*b['orr']+b['x']*b['xp']
        t=(-2*(b['K2']*phi+3*(phi_prime+phi))+b['x']**2*phi)/denom
        dy=b['x']*t
        theta=2*b['K2']*(phi_prime+phi-b['x']*dy/2)/(3*b['om']+4*b['orr'])
        return np.array([phi,-3*t,theta,-4*t,theta,dy,b['xp']*t])

    def rhs(self,n,state):
        phi,dn,tm,dr,tr,dy,w=state
        b=self.coefficients(n)
        om,orr,x,beta,by,k2=(b[k] for k in ['om','orr','x','beta','by','K2'])
        pp=-phi+(3*om*tm+4*orr*tr)/(2*k2)+x*dy/2
        return np.array([
            pp,
            -tm+3*pp,
            -(2+b['h']+beta*x)*tm+k2*(phi+beta*dy),
            -4*tr/3+4*pp,
            -(1+b['h'])*tr+k2*(dr/4+phi),
            w,
            -(3+b['h'])*w-(k2+3*om*(by+beta**2))*dy
                +4*x*pp-3*beta*om*(dn+2*phi),
        ])

    def integrate(self,initial=None):
        return solve_ivp(self.rhs,[self.background.n_initial,0.],
                         self.initial() if initial is None else initial,
                         method='DOP853',rtol=self.rtol,atol=self.atol,
                         dense_output=True,max_step=.08)

    @cached_property
    def solution(self):
        sol=self.integrate()
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol

    def diagnostics(self,n,state):
        phi,dn,tm,dr,tr,dy,w=state
        b=self.coefficients(n)
        deriv=self.rhs(n,state)
        pp=deriv[0]
        source=(3*b['om']*(dn+b['beta']*dy)+3*b['orr']*dr+
                b['x']*w-b['x']**2*phi)/2
        residual=b['K2']*phi+3*(pp+phi)+source
        scale=abs(b['K2']*phi)+3*(abs(pp)+abs(phi))+abs(source)+1e-30
        ds=b['by']*b['x']*dy+b['beta']*w
        delta=dn-3*b['beta']*dy+3*(1+b['bn'])*tm/b['K2']
        delta_prime=(deriv[1]-3*ds+3/b['K2']*(b['bnp']*tm+
                     (1+b['bn'])*deriv[2]+2*(1+b['h'])*(1+b['bn'])*tm))
        return dict(constraint_00_relative=float(abs(residual)/scale),
                    delta_comoving_J=float(delta),
                    growth_rate_J=float(delta_prime/(delta*(1+b['bn']))),
                    phi_J=float(phi-b['beta']*dy),
                    psi_J=float(phi+b['beta']*dy),
                    scalar_mass_squared_over_HE_squared=float(3*b['om']*(b['by']+b['beta']**2)),
                    sigma_friction_N=float(3+b['h']+b['A_n_over_A']),
                    K=float(np.sqrt(b['K2'])))

    def check_constraints(self,sol=None):
        sol=self.solution if sol is None else sol
        ns=np.linspace(self.background.n_initial,0.,1601)
        diagnostics=[self.diagnostics(n,sol.sol(n)) for n in ns]
        return dict(max_constraint_00_relative=max(x['constraint_00_relative'] for x in diagnostics),
                    minimum_scalar_mass_squared_over_HE_squared=min(x['scalar_mass_squared_over_HE_squared'] for x in diagnostics),
                    minimum_sigma_friction_N=min(x['sigma_friction_N'] for x in diagnostics))

    def quasistatic_comparison(self,n_start=-np.log(101.)):
        # Match the full NUMBER contrast and its derivative at a_E=1/101.
        state=self.solution.sol(n_start)
        initial=[state[1],self.rhs(n_start,state)[1]]
        def rhs(n,s):
            b=self.coefficients(n)
            force=1+2*b['beta']**2*b['K2']/(b['K2']+3*b['om']*(b['by']+b['beta']**2))
            return [s[1],-(2+b['h']+b['bn'])*s[1]+1.5*b['om']*force*s[0]]
        sol=solve_ivp(rhs,[n_start,0.],initial,method='DOP853',
                      rtol=2e-11,atol=2e-19,max_step=.08)
        if not sol.success:
            raise RuntimeError(sol.message)
        return float(sol.y[0,-1]/self.solution.y[1,-1]-1)


def controles_analytiques():
    # EdS: Phi is constant and delta=-2Phi-(2/3)K^2 Phi exactly.
    eds=ModesLineaires(FondAnalytique('dust'),k_sur_HJ0=30.)
    sol=eds.solution
    ns=np.linspace(eds.background.n_initial,0.,301)
    states=sol.sol(ns)
    exact=-2*eds.amplitude-(2/3)*eds.k**2*np.exp(ns)*eds.amplitude
    dust_error=float(np.max(abs(states[1]/exact-1)))
    phi_error=float(np.max(abs(states[0]/eds.amplitude-1)))
    assert dust_error<2e-8 and phi_error<2e-8
    # Pure radiation: Phi=3(sin u-u cos u)/u^3, u=k eta/sqrt(3).
    rad=ModesLineaires(FondAnalytique('radiation'),k_sur_HJ0=30.)
    def exact_radiation(n):
        u=rad.k*np.exp(n)/np.sqrt(3)
        if u<.02:
            p=1-u*u/10+u**4/280-u**6/15120
            pp=-u*u/5+u**4/70-u**6/2520
        else:
            p=3*(np.sin(u)-u*np.cos(u))/u**3
            pp=3*np.sin(u)/u-3*p
        return rad.amplitude*p,rad.amplitude*pp
    ph,pp=exact_radiation(rad.background.n_initial)
    radsol=rad.integrate(rad.initial(phi=ph,phi_prime=pp))
    assert radsol.success
    error=float(max(abs(radsol.sol(n)[0]-exact_radiation(n)[0])/rad.amplitude for n in ns))
    assert error<3e-8
    return dict(EdS_density_relative_error=dust_error,EdS_constant_potential_relative_error=phi_error,
                radiation_exact_potential_absolute_error_per_initial_amplitude=error,
                EdS_constraint=eds.check_constraints(),radiation_constraint=rad.check_constraints(radsol))


def controle_spectateur(background):
    # For k=0 and nonzero initial velocity, a_E^3 A H_E delta_sigma_N is conserved.
    def rhs(n,state):
        b=background.at(n)
        return [state[1],-(3+b['h']+b['A_n_over_A'])*state[1]]
    sol=solve_ivp(rhs,[background.n_initial,0.],[1e-8,1e-9],
                  method='DOP853',rtol=2e-12,atol=1e-30,
                  max_step=.08,dense_output=True)
    assert sol.success
    ns=np.linspace(background.n_initial,0.,301)
    currents=np.array([np.exp(3*n)*background.at(n)['A']*
                       np.sqrt(background.at(n)['e2'])*sol.sol(n)[1] for n in ns])
    err=float(np.max(abs(currents/currents[0]-1)))
    assert err<2e-8
    return {'long_wavelength_current_relative_error':err,
            'linear_stress_tensor_on_zero_charge_background':0,
            'second_order_stress_tensor_not_zero':True}


def run():
    root=Path(__file__).resolve().parent
    mm=json.loads((root/'resultats.json').read_text())['reference_GR']['mu_m']
    analytic=controles_analytiques()
    rows=[]
    baselines={}
    for qi in [0.,.01,.1]:
        background=FondPerturbations(FondUniversel(q_initial=qi,mu_m=mm))
        for k in [3.,30.,300.]:
            modes=ModesLineaires(background,k_sur_HJ0=k)
            checks=modes.check_constraints()
            assert checks['max_constraint_00_relative']<3e-7,checks
            assert checks['minimum_sigma_friction_N']>0
            d=modes.diagnostics(0.,modes.solution.y[:,-1])
            if qi==0:
                baselines[k]=d
            row=dict(q_initial=qi,k_over_HJ0=k,
                     delta_comoving_J_today=d['delta_comoving_J'],
                     growth_rate_J_today=d['growth_rate_J'],
                     growth_response_ratio_to_GR=d['delta_comoving_J']/baselines[k]['delta_comoving_J'],
                     growth_rate_difference_from_GR=d['growth_rate_J']-baselines[k]['growth_rate_J'],
                     lensing_potential_today=d['phi_J']+d['psi_J'],checks=checks)
            if k==300:
                row['quasistatic_number_contrast_relative_error_from_aE_1_over_101']=modes.quasistatic_comparison()
            rows.append(row)
    background=FondPerturbations(FondUniversel(q_initial=.01,mu_m=mm))
    base=ModesLineaires(background,k_sur_HJ0=300.)
    refined=ModesLineaires(background,k_sur_HJ0=300.,rtol=2e-11,atol=2e-20)
    d0=base.diagnostics(0.,base.solution.y[:,-1])
    d1=refined.diagnostics(0.,refined.solution.y[:,-1])
    refinement=abs(d1['delta_comoving_J']/d0['delta_comoving_J']-1)
    assert refinement<2e-8
    # Propagation effect only; no binary waveform-generation calibration.
    gw=[]
    for zz in [1.,10.,1000.]:
        model=background.model
        s=model.solution
        n=brentq(lambda nn:nn+s['norm']-.5*np.log(model.geometry(s['integration'].sol(nn)[0])[0])
                 +np.log1p(zz),model.n_initial,0.,xtol=2e-14,rtol=2e-14)
        gw.append({'redshift_J':zz,'dL_GW_over_dL_EM_propagation_only':float(background.at(n)['c'])})
    result=dict(status='linear stability and transfer-function calculation, not an observational likelihood',
                scope='one dust fluid + perfect radiation; no baryon-photon coupling, neutrino hierarchy or recombination',
                initial_amplitude=1e-8,
                initial_conditions='radiation-era approximate adiabatic mode; both Einstein constraints enforced exactly; no independent scalar isocurvature mode',
                number_of_modes=len(rows),symbolic_controls=controle_symbolique(),analytic_controls=analytic,
                candidate_density_response_refinement_relative_change=float(refinement),
                spectator_sigma=controle_spectateur(background),
                modes=rows,GW_propagation=gw,
                observations_tested_here=[],
                missing=['realistic species and thermal history','primordial perturbation generation',
                         'CMB and large-scale-structure likelihoods','nonlinear structure and compact-body tests',
                         'microscopic derivation and UV control of the effective action'],
                full_goal_achieved=False)
    (root/'perturbations-universelles.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
