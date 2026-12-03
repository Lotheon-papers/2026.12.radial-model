"""Deux branches primordiales conditionnelles: k=+1 rebond, k=-1 sommet regulier.

Extension explicite de l'action effective: inflaton materiel, potentiel plateau,
transfert phenomenologique conservateur vers un fluide radiatif. Aucun instanton,
spectre primordial, calcul de thermalisation ou raccordement tardif complet.
Unites: M=1, temps tau=m*t_E, a=A/m, I=M*i, rho=m^2*M^2*r.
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


def controles_symboliques():
    H,b,L,Lp,qv,iv,C,W,Wi,R,gamma,V0=sp.symbols(
        'H b L Lp qv iv C W Wi R gamma V0',real=True)
    qvv=-3*H*qv-Lp*qv**2/(2*L)-b*(-C**2*iv**2+4*C**4*W)/L
    ivv=-(3*H+2*b*qv+C*gamma)*iv-C**2*Wi
    rd=-4*H*R+C**3*gamma*iv**2
    # Include C_dot=b*qdot*C and L_dot=L_q*qdot.
    rho=L*qv*qv/2+C*C*iv*iv/2+C**4*W+R+V0
    pressure=L*qv*qv/2+C*C*iv*iv/2-C**4*W+R/3-V0
    derivative=(sp.diff(rho,L)*Lp*qv+sp.diff(rho,qv)*qvv+
                sp.diff(rho,C)*b*qv*C+sp.diff(rho,iv)*ivv+
                sp.diff(rho,W)*Wi*iv+sp.diff(rho,R)*rd)
    assert sp.simplify(derivative+3*H*(rho+pressure))==0
    A,p,k=sp.symbols('A p k',real=True)
    accel=-(rho+3*pressure)/6
    constraint_derivative=2*p*A*accel-2*A*p*rho/3-A*A*derivative/3
    assert sp.simplify(constraint_derivative.subs(H,p/A))==0
    return {'total_continuity':'rho_dot+3H(rho+p)=0',
            'Friedmann_constraint_transport':'d[p^2+k-A^2*rho/3]/dtau=0',
            'Gamma_is_phenomenological_not_a_quantum_production_calculation':True}


@dataclass
class PhasePrimordiale:
    curvature: int=1
    inflaton_initial: float=5.6
    q_initial: float=.01
    gamma0: float=.01
    decay_threshold: float=.3
    decay_width: float=.05
    late_vacuum: float=7.3101e-111
    open_start: float=1e-5
    rtol: float=2e-10
    max_step: float=.15

    def __post_init__(self):
        if self.curvature not in [-1,1]:
            raise ValueError('k=+1 ou -1 requis')
        self.kernel=FondUniversel(q_initial=self.q_initial)

    @staticmethod
    def potential(i):
        s=np.sqrt(2/3)
        e=np.exp(-s*i)
        return .75*(1-e)**2,1.5*s*e*(1-e)

    def rate(self,i):
        if i>=self.decay_threshold:
            return 0.
        return self.gamma0*np.exp(-(self.decay_width/(self.decay_threshold-i))**2)

    def coefficients(self,q):
        f,ell,lp,b,bp,beta,by=self.kernel.geometry(q)
        c=np.sqrt((1+self.kernel.epsilon)/f)
        return c,ell,lp,b,bp,beta

    def quantities(self,state):
        q,qv,i,iv,comoving_r,a,p=state
        c,ell,lp,b,bp,beta=self.coefficients(q)
        w,wi=self.potential(i)
        rad=comoving_r/a**4
        ki=.5*c*c*iv*iv
        kq=.5*ell*qv*qv
        vi=c**4*w
        rho=self.late_vacuum+kq+ki+vi+rad
        pressure=-self.late_vacuum+kq+ki-vi+rad/3
        accel=(self.late_vacuum+vi-2*ki-2*kq-rad)/3
        h=p/a
        qvv=-3*h*qv-lp*qv*qv/(2*ell)-b*(-2*ki+4*vi)/ell
        ivv=-(3*h+2*b*qv+c*self.rate(i))*iv-c*c*wi
        return dict(c=c,L=ell,Lp=lp,b=b,bp=bp,beta=beta,w=w,wi=wi,rad=rad,
                    ki=ki,kq=kq,vi=vi,rho=rho,pressure=pressure,
                    accel=accel,h=h,qvv=qvv,ivv=ivv,
                    hj=(h+b*qv)/c,
                    constraint=(p*p+self.curvature-a*a*rho/3),
                    constraint_scale=(p*p+1+a*a*rho/3))

    def initial(self):
        q,i=self.q_initial,self.inflaton_initial
        c,ell,lp,b,bp,beta=self.coefficients(q)
        w,wi=self.potential(i)
        vi=c**4*w
        rho0=self.late_vacuum+vi
        if self.curvature==1:
            return 0.,np.array([q,0.,i,0.,0.,np.sqrt(3/rho0),0.])
        t=self.open_start
        # Analytic regular series, Gamma exactly zero in a neighbourhood.
        qq=q-b*vi*t*t/(2*ell)
        qv=-b*vi*t/ell
        ii=i-c*c*wi*t*t/8
        iv=-c*c*wi*t/4
        a=t+rho0*t**3/18
        state=np.array([qq,qv,ii,iv,0.,a,1.])
        rho=self.quantities(state)['rho']
        state[-1]=np.sqrt(1+a*a*rho/3)
        return t,state

    def rhs(self,t,state):
        q,qv,i,iv,comoving_r,a,p=state
        s=self.quantities(state)
        source=a**4*s['c']**3*self.rate(i)*iv**2
        return [qv,s['qvv'],iv,s['ivv'],source,p,a*s['accel']]

    def end_inflation(self,t,state):
        return self.quantities(state)['accel']

    def curvature_small(self,t,state):
        return state[-1]-10.

    def radiation_dominated(self,t,state):
        s=self.quantities(state)
        return s['ki']+s['vi']-1e-8*s['rad']

    radiation_dominated.terminal=True
    radiation_dominated.direction=-1
    end_inflation.direction=-1
    curvature_small.direction=1

    @cached_property
    def solution(self):
        t,state=self.initial()
        sol=solve_ivp(self.rhs,[t,10000.],state,method='DOP853',rtol=self.rtol,
                      atol=np.array([1e-40,1e-40,2e-16,2e-16,1e-24,2e-13,2e-13]),
                      max_step=self.max_step,dense_output=True,
                      events=[self.end_inflation,self.curvature_small,self.radiation_dominated])
        if not sol.success or len(sol.t_events[0])==0 or len(sol.t_events[1])==0 or len(sol.t_events[2])!=1:
            raise RuntimeError('Evolution primordiale incomplete: '+sol.message)
        return sol

    def controls(self):
        sol=self.solution
        ns=np.unique(np.concatenate([sol.t,np.linspace(sol.t[0],sol.t[-1],3001)]))
        max_constraint=0.
        max_continuity=0.
        min_rad=np.inf
        max_log_C_dot=-np.inf
        min_log_C_dot=np.inf
        for t in ns:
            state=sol.sol(t)
            q,qv,i,iv,R,a,p=state
            s=self.quantities(state)
            max_constraint=max(max_constraint,abs(s['constraint'])/s['constraint_scale'])
            kd=(.5*s['Lp']*qv**3+s['L']*qv*s['qvv']+
                s['c']**2*iv*s['ivv']+s['b']*qv*s['c']**2*iv**2)
            vd=4*s['b']*qv*s['vi']+s['c']**4*s['wi']*iv
            rd=-4*s['h']*s['rad']+s['c']**3*self.rate(i)*iv**2
            enthalpy=2*s['kq']+2*s['ki']+4*s['rad']/3
            resid=kd+vd+rd+3*s['h']*enthalpy
            scale=abs(kd)+abs(vd)+abs(rd)+abs(3*s['h']*enthalpy)+1e-40
            max_continuity=max(max_continuity,abs(resid)/scale)
            min_rad=min(min_rad,s['rad'])
            max_log_C_dot=max(max_log_C_dot,s['b']*qv)
            min_log_C_dot=min(min_log_C_dot,s['b']*qv)
            assert s['c']>0 and s['L']>0
        assert max_constraint<2e-7
        assert max_continuity<3e-12
        assert min_rad>=-1e-22
        return dict(max_constraint_metric_normalized=float(max_constraint),
                    max_continuity_local_normalized=float(max_continuity),
                    minimum_radiation_density=float(min_rad),
                    maximum_dlnC_dtau=float(max_log_C_dot),
                    minimum_dlnC_dtau=float(min_log_C_dot),
                    samples=len(ns),nfev=sol.nfev)

    def diagnostics(self):
        sol=self.solution
        ti=sol.t_events[0][0]
        tc=sol.t_events[1][0]
        end=sol.y[:,-1]
        si=self.quantities(sol.sol(ti))
        se=self.quantities(end)
        ai,ac=sol.sol(ti)[-2],sol.sol(tc)[-2]
        efolds=np.log(ai/ac)
        # Conditional late calibration, not an observational inference.
        m_over_M=1e-5
        H0_over_M=5.9e-61
        T0_over_M=9.65e-32
        g_rad=100.
        g_entropy_now=4.
        temperature_over_M=np.sqrt(m_over_M)*(30*se['rad']/(np.pi**2*g_rad))**.25/se['c']
        log_curv=(2*np.log(m_over_M/H0_over_M)-2*np.log(end[-2]*se['c'])+
                  2*np.log(T0_over_M/temperature_over_M)+
                  (2/3)*np.log(g_entropy_now/g_rad))
        # Conditional horizon matching and leading single-field slow-roll
        # screen. No coupled mode equation or CMB likelihood is solved here.
        log_kappa=np.log(220.)-.5*log_curv  # k_pivot/H0 declared as 220
        tp=brentq(lambda t:np.log(sol.sol(t)[-1])-log_kappa,tc,ti,
                  xtol=2e-10,rtol=2e-12)
        pivot=sol.sol(tp)
        spv=self.quantities(pivot)
        qq,qv,ii,iv,rr,aa,pp=pivot
        hdot=-(spv['kq']+spv['ki']+2*spv['rad']/3)+self.curvature/aa**2
        kdot=(.5*spv['Lp']*qv**3+spv['L']*qv*spv['qvv']+
              spv['c']**2*iv*spv['ivv']+spv['b']*qv*spv['c']**2*iv**2)
        rdot=-4*spv['h']*spv['rad']+spv['c']**3*self.rate(ii)*iv**2
        hddot=-kdot-2*rdot/3-2*self.curvature*spv['h']/aa**2
        eps=-hdot/spv['h']**2
        epsdot=-hddot/spv['h']**2+2*hdot**2/spv['h']**3
        eps2=epsdot/(spv['h']*eps)
        sr=np.sqrt(2/3)
        ex=np.exp(-sr*ii)
        wii=1.5*sr**2*(-ex+2*ex**2)
        epsv=.5*(spv['wi']/spv['w'])**2
        etav=wii/spv['w']
        screen=dict(N_pivot_to_end=float(np.log(ai/aa)),
                    k_pivot_over_H0_declared=220.,epsilon1=float(eps),epsilon2=float(eps2),
                    ns_first_order_Hubble=float(1-2*eps-eps2),
                    ns_first_order_potential=float(1-6*epsv+2*etav),
                    tensor_scalar_ratio_first_order=float(16*eps),
                    scalar_amplitude_first_order=float(m_over_M**2*spv['h']**2/(8*np.pi**2*eps)),
                    q_at_pivot=float(qq),beta_at_pivot=float(spv['beta']),
                    abs_Omega_k_at_pivot=float(1/pp**2),Gamma_at_pivot=float(self.rate(ii)),
                    k_physical_at_initial_surface_over_M=float(np.exp(log_kappa)*m_over_M/
                        (self.coefficients(self.initial()[1][0])[0]*self.initial()[1][-2])),
                    assumptions=['Near-single-field adiabatic state','Vacuum prescription not derived',
                        'Leading slow-roll approximation','Thermal calibration declared above'],
                    is_a_primordial_spectrum_or_CMB_likelihood=False)
        q0=self.q_initial
        c0,L0,lp0,b0,bp0,beta0=self.coefficients(q0)
        w0,_wi0=self.potential(self.inflaton_initial)
        rho0=self.late_vacuum+c0**4*w0
        rj0=(4*rho0-24*beta0**2*c0**4*w0)/c0**2
        result=dict(k=self.curvature,i_initial=self.inflaton_initial,q_initial=q0,
                    gamma0_over_m=self.gamma0,decay_threshold=self.decay_threshold,
                    tau_inflation_end=float(ti),
                    efolds_from_abs_Omega_k_0_01_to_first_inflation_end=float(efolds),
                    log10_abs_Omega_k_at_inflation_end=float(np.log10(1/sol.sol(ti)[-1]**2)),
                    tau_radiation_completion=float(sol.t[-1]),
                    final_inflaton_to_radiation=float((se['ki']+se['vi'])/se['rad']),
                    final_radiation_fraction_of_E_energy=float(se['rad']/se['rho']),
                    final_log10_abs_q=float(np.log10(abs(end[0]))),
                    final_C=float(se['c']),
                    initial_to_final_material_ruler_factor=float(c0/se['c']),
                    radiation_temperature_equivalent_over_sqrt_mM=float(temperature_over_M/np.sqrt(m_over_M)),
                    origin_R_E_over_m2=float(4*rho0),origin_R_J_over_m2=float(rj0),
                    origin_Kretschmann_E_over_m4=float(8*rho0**2/3),
                    conditional_late_curvature=dict(sign=-self.curvature,
                        log10_abs_Omega_k_today=float(log_curv/np.log(10)),
                        assumptions={'m_over_M':m_over_M,'H0_over_M':H0_over_M,'T0_over_M':T0_over_M,
                                     'g_rad_and_entropy_reheat':g_rad,'g_entropy_now':g_entropy_now,
                                     'entropy_conserved_after_reheat':True,
                                     'thermalization_is_assumed_for_temperature':True},
                        is_a_full_late_cosmology_fit=False),
                    conditional_slow_roll_screen=screen,
                    controls=self.controls())
        if self.curvature==1:
            _t0,state=self.initial()
            past=solve_ivp(self.rhs,[0.,-1.],state,method='DOP853',rtol=self.rtol,
                           atol=2e-15,dense_output=True,max_step=.03)
            assert past.success
            past_hj=self.quantities(past.y[:,-1])['hj']
            future_hj=self.quantities(sol.sol(1.))['hj']
            hj_dot=(rho0/3-4*beta0**2*c0**4*w0)/c0**2
            assert past_hj<0 and future_hj>0 and hj_dot>0
            result['local_material_bounce']=dict(HJ_at_bounce=0.,
                minimum_material_scale_factor_times_m=float(c0*np.sqrt(3/rho0)),
                HJ_dot_over_m2=float(hj_dot),HJ_past_tau_minus_1=float(past_hj),
                HJ_future_tau_plus_1=float(future_hj),
                complete_contracting_past_constructed=False,
                spatial_slice_is_S3_not_a_single_event=True)
        else:
            result['regular_vertex']=dict(series='A=tau+rho0*tau^3/18+O(tau^5); scalars even in tau; radiation zero locally',
                 initial_H_is_coordinate_divergent_but_curvature_finite=True,
                 nucleation_or_white_hole_geometry_constructed=False)
        return result


def run():
    rows=[]
    for k,i in [(1,5.6),(-1,5.6),(1,5.8),(-1,5.8)]:
        rows.append(PhasePrimordiale(curvature=k,inflaton_initial=i).diagnostics())
    base=PhasePrimordiale(curvature=1,inflaton_initial=5.6)
    ref=PhasePrimordiale(curvature=1,inflaton_initial=5.6,rtol=2e-11,max_step=.075)
    nb=np.log(base.solution.sol(base.solution.t_events[0][0])[-2])
    nr=np.log(ref.solution.sol(ref.solution.t_events[0][0])[-2])
    refinement=abs(nr-nb)
    assert refinement<2e-7
    op=PhasePrimordiale(curvature=-1,inflaton_initial=5.6)
    small=PhasePrimordiale(curvature=-1,inflaton_initial=5.6,open_start=1e-6)
    no=np.log(op.solution.sol(op.solution.t_events[0][0])[-2])
    nn=np.log(small.solution.sol(small.solution.t_events[0][0])[-2])
    start_change=abs(no-nn)
    assert start_change<2e-7
    result=dict(status='conditional primordial extension; no full emergent universe or observational validation',
                new_postulates=['Material canonical inflaton with plateau potential',
                    'Gamma_J(I) smooth, nonnegative, zero above threshold; phenomenological fluid transfer',
                    'Homogeneous isotropic initial data and zero sigma scaling charge',
                    'No primordial conserved matter or radiation bath at the regular open vertex'],
                symbolic=controles_symboliques(),branches=rows,
                closed_refinement_change_in_log_a_end=float(refinement),
                open_start_refinement_change_in_log_a_end=float(start_change),
                missing=['Quantum creation state or global pre-bounce completion',
                    'Perturbations of the new two-field/dissipative curved model',
                    'Microscopic decay, thermalization and real species abundances',
                    'UV matching of the induced sector after adding the inflaton',
                    'Full late-time and primordial observational likelihoods'],
                full_goal_achieved=False)
    root=Path(__file__).resolve().parent
    (root/'phase-primordiale.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
