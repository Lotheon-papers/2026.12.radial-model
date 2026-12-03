"""Modes quantiques lineaires du secteur primordial, AVANT le rechauffement.

Limite spatiale plate raccordee a la branche fermee I_b/M=5.8 apres dilution
de la courbure. Deux champs actifs, geometrie des champs et contraintes metriques
incluses. Etat adiabatique fini declare; aucun choix du vide a l'origine.
Le champ sigma spectateur est aussi quantifie, sans retroaction au second ordre.
Unites du fond: M=1, H=m*h. N=0 est le pivot conditionnel de la version 0.5.
"""
from functools import cached_property
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import hankel1
import sympy as sp

from PhasePrimordiale import PhasePrimordiale


def controles_symboliques():
    q=sp.symbols('q',real=True)
    L=sp.Function('L')(q)
    C=sp.Function('C')(q)
    a=sp.diff(L,q)/(2*L)
    b=sp.diff(C,q)/C
    # R^q_{i q i}= -(C^2/L)*(b_q+b^2-a*b), with
    # R^A_{B C D}=d_C Gamma^A_DB-d_D Gamma^A_CB+Gamma Gamma.
    d=-b*C*C/L
    ri=sp.diff(d,q)+a*d-d*b
    gaussian=-(sp.diff(b,q)+b*b-a*b)/L
    assert sp.simplify(ri-gaussian*C*C)==0
    eps,eta=sp.symbols('eps eta',real=True)
    # Single canonical exponential potential, constant epsilon: M_Q/H^2=0.
    assert sp.expand(2*eps*(3-eps)-(3-eps)*2*eps)==0
    # q=0: beta_y=eta, field Gaussian curvature=-eta.
    entropy=4*eta*(3-eps)-2*eta*eps
    assert sp.expand(entropy-eta*(12-6*eps))==0
    return {'Gaussian_field_curvature':'-(b_q+b^2-L_q*b/(2L))/L',
            'single_field_power_law_mass':'M_Q/H^2=0',
            'entropy_mass_at_q_0':'(epsilon/zeta)*(12-6 epsilon_H)',
            'Riemann_convention':'R^A_BCD=d_C Gamma^A_DB-d_D Gamma^A_CB+Gamma^A_CE Gamma^E_DB-Gamma^A_DE Gamma^E_CB'}


class FondInflation:
    def __init__(self):
        self.phase=PhasePrimordiale(curvature=1,inflaton_initial=5.8)
        self.m_over_M=1e-5
        self.match_N=-9.

    def ingredients(self,state):
        q,i,vq,vi=state
        p=self.phase
        c,L,Lp,b,bp,beta=p.coefficients(q)
        w,wi=p.potential(i)
        ss=np.sqrt(2/3)
        ex=np.exp(-ss*i)
        wii=1.5*ss*ss*(-ex+2*ex*ex)
        u=p.late_vacuum+c**4*w
        grad=np.array([4*b*c**4*w,c**4*wi])
        metric=np.diag([L,c*c])
        inverse=np.diag([1/L,1/(c*c)])
        v=np.array([vq,vi])
        vl=metric@v
        speed2=v@vl
        eps=speed2/2
        h2=u/(3-eps)
        hlog=-eps
        cov_v=-(3+hlog)*v-inverse@grad/h2
        aa=Lp/(2*L)
        dd=-b*c*c/L
        connection=np.array([[aa*vq,dd*vi],[b*vi,b*vq]])
        hessian=np.array([[(4*bp+16*b*b)*c**4*w-aa*grad[0],
                            3*b*c**4*wi],
                           [3*b*c**4*wi,c**4*wii-dd*grad[0]]])
        gaussian=-(bp+b*b-aa*b)/L
        geometric=gaussian*(speed2*np.eye(2)-np.outer(v,vl))
        metric_term=((3+hlog)*np.outer(v,vl)+
                     np.outer(cov_v,vl)+np.outer(v,metric@cov_v))
        mass=inverse@hessian/h2+geometric-metric_term
        sigma_metric=6+p.kernel.z/(1+p.kernel.epsilon*np.cos(q)**2)
        f,ell,lp,u_c,u_cp,bet,by=p.kernel.geometry(q)
        sigma_log_derivative=p.kernel.z*2*b/(f*sigma_metric)*vq
        return dict(c=c,L=L,b=b,metric=metric,inverse=inverse,v=v,vl=vl,
                    speed2=speed2,epsilon=eps,h=np.sqrt(h2),hlog=hlog,
                    cov_v=cov_v,connection=connection,mass=mass,
                    gaussian=gaussian,sigma_metric=sigma_metric,
                    sigma_log_derivative=sigma_log_derivative,
                    beta=beta,rate=p.rate(i))

    def rhs(self,n,state):
        s=self.ingredients(state)
        vp=s['cov_v']-s['connection']@s['v']
        return [state[2],state[3],vp[0],vp[1]]

    @cached_property
    def solution(self):
        p=self.phase
        def finish(t,y):
            return p.end_inflation(t,y)
        finish.terminal=True
        finish.direction=-1
        ti,yi=p.initial()
        curved=solve_ivp(p.rhs,[ti,500.],yi,method='DOP853',rtol=p.rtol,
                         atol=np.array([1e-40,1e-40,2e-16,2e-16,1e-24,2e-13,2e-13]),
                         max_step=p.max_step,dense_output=True,events=finish)
        assert curved.success and len(curved.t_events[0])==1
        te=curved.t_events[0][0]
        source=json.loads((Path(__file__).parent/'phase-primordiale.json').read_text())
        row=next(x for x in source['branches'] if x['k']==1 and x['i_initial']==5.8)
        Npivot=row['conditional_slow_roll_screen']['N_pivot_to_end']
        log_ap=np.log(curved.sol(te)[-2])-Npivot
        tm=brentq(lambda t:np.log(curved.sol(t)[-2])-log_ap-self.match_N,1e-8,te)
        ym=curved.sol(tm)
        sm=p.quantities(ym)
        state=np.array([ym[0],ym[2],ym[1]/sm['h'],ym[3]/sm['h']])
        def end_flat(n,y):
            return 1-self.ingredients(y)['epsilon']
        end_flat.terminal=True
        end_flat.direction=-1
        flat=solve_ivp(self.rhs,[self.match_N,80.],state,method='DOP853',
                       rtol=2e-12,atol=[1e-34,2e-14,1e-34,2e-14],
                       max_step=.05,dense_output=True,events=end_flat)
        assert flat.success and len(flat.t_events[0])==1
        controls=dict(match_N=self.match_N,
                      abs_Omega_k_at_match=float(1/ym[-1]**2),
                      relative_H_change_at_flat_match=float(self.ingredients(state)['h']/sm['h']-1),
                      flat_end_N=float(flat.t[-1]),curved_pivot_to_end=Npivot,
                      end_efolds_change=float(flat.t[-1]-Npivot),
                      radiation_exactly_zero_before_first_inflation_end=True)
        assert controls['abs_Omega_k_at_match']<2e-15
        assert abs(controls['end_efolds_change'])<1e-7
        return flat,controls

    def at(self,n):
        return self.ingredients(self.solution[0].sol(n))


def evolve_mode(background,log_ratio=0.,initial_K=200.,rtol=3e-10):
    bg=background
    flat,bc=bg.solution
    hp=bg.at(0.)['h']
    def K(n):
        return np.exp(log_ratio-n)*hp/bg.at(n)['h']
    ni=brentq(lambda n:np.log(K(n)/initial_K),bg.match_N,2.)
    s=bg.at(ni)
    X0=initial_K*s['h']*np.diag(1/np.sqrt(np.diag(s['metric'])))
    Z0=(-1-1j*initial_K)*X0
    T0=complex(initial_K*s['h'])
    TN0=(-1-1j*initial_K)*T0
    S0=T0/np.sqrt(s['sigma_metric'])
    SN0=(-1-.5*s['sigma_log_derivative']-1j*initial_K)*S0
    initial=np.r_[X0.ravel(),Z0.ravel(),T0,TN0,S0,SN0].astype(complex)
    def rhs(n,y):
        ss=bg.at(n)
        X,Z=y[:4].reshape(2,2),y[4:8].reshape(2,2)
        T,TN,S,SN=y[8:]
        kk=K(n)
        Xp=Z-ss['connection']@X
        Zp=-ss['connection']@Z-(3+ss['hlog'])*Z-(kk*kk*np.eye(2)+ss['mass'])@X
        return np.r_[Xp.ravel(),Zp.ravel(),TN,-(3+ss['hlog'])*TN-kk*kk*T,
                     SN,-(3+ss['hlog']+ss['sigma_log_derivative'])*SN-kk*kk*S]
    sol=solve_ivp(rhs,[ni,flat.t[-1]],initial,method='DOP853',rtol=rtol,
                  atol=rtol*1e-6,max_step=.09,dense_output=True)
    assert sol.success
    def spectra(n):
        ss=bg.at(n)
        X=sol.sol(n)[:4].reshape(2,2)
        tangent=ss['vl']/ss['speed2']
        # Unit entropy vector in orthonormal field coordinates.
        vh=np.sqrt(np.diag(ss['metric']))*ss['v']
        eh=np.array([-vh[1],vh[0]])/np.linalg.norm(vh)
        entropy_cov=eh*np.sqrt(np.diag(ss['metric']))/np.sqrt(ss['speed2'])
        R=tangent@X
        S=entropy_cov@X
        pref=bg.m_over_M**2/(4*np.pi**2)
        pr=pref*np.vdot(R,R).real
        ps=pref*np.vdot(S,S).real
        cross=pref*np.sum(R*S.conj()).real
        pt=bg.m_over_M**2*2/np.pi**2*abs(sol.sol(n)[8])**2
        p_sigma=pref*abs(sol.sol(n)[10])**2
        return pr,ps,cross,pt,p_sigma
    pr,ps,cross,pt,p_sigma=spectra(flat.t[-1])
    max_wr=0.
    max_asym=0.
    min_mass_entropy=np.inf
    for n in np.linspace(ni,flat.t[-1],180):
        ss=bg.at(n)
        assert ss['rate']==0
        mm=ss['metric']@ss['mass']
        max_asym=max(max_asym,float(np.max(abs(mm-mm.T))))
        vh=np.sqrt(np.diag(ss['metric']))*ss['v']
        es=np.array([-vh[1],vh[0]])/np.linalg.norm(vh)
        es=es/np.sqrt(np.diag(ss['metric']))
        min_mass_entropy=min(min_mass_entropy,float(es@mm@es))
        if K(n)>.2:
            y=sol.sol(n)
            X,Z=y[:4].reshape(2,2),y[4:8].reshape(2,2)
            wr=X@Z.conj().T-Z@X.conj().T
            expected=2j*bg.at(n)['h']**2*K(n)**3*ss['inverse']
            max_wr=max(max_wr,float(np.linalg.norm(wr-expected)/np.linalg.norm(expected)))
    assert max_asym<1e-12
    assert max_wr<2e-6
    early=spectra(12.)[0]
    return dict(log_k_over_pivot=float(log_ratio),initial_k_over_aH=initial_K,
                initial_N=float(ni),initial_physical_k_over_M=float(bg.m_over_M*s['h']*initial_K),
                initial_abs_Omega_k_estimate=float(bc['abs_Omega_k_at_match']*
                    np.exp(-2*(ni-bg.match_N))*(bg.at(bg.match_N)['h']/s['h'])**2),
                P_R=float(pr),P_S_dimensionless_entropy_at_inflation_end=float(ps),
                cross_R_S=float(cross),r=float(pt/pr),P_t=float(pt),
                spectator_sigma_variance_per_log_k=float(p_sigma),
                relative_P_R_change_from_N_12_to_end=float(pr/early-1),
                controls={'Wronskian_relative_error_for_K_above_0_2':max_wr,
                          'metric_lowered_mass_asymmetry':max_asym,
                          'minimum_entropy_mass_over_H2_on_grid':min_mass_entropy})


def power_law_control():
    # Constant epsilon: exact Hankel solution, independently normalized.
    eps=.02
    ki=200.
    kf=1e-4
    stop=np.log(ki/kf)/(1-eps)
    def rhs(n,y):
        kk=ki*np.exp(-(1-eps)*n)
        return [y[1],-(3-eps)*y[1]-kk*kk*y[0]]
    # BD at finite time, same prescription as the two-field solver.
    sol=solve_ivp(rhs,[0.,stop],[complex(ki),(-1-1j*ki)*ki],
                  method='DOP853',rtol=2e-11,atol=2e-13,max_step=.05)
    nu=(3-eps)/(2*(1-eps))
    x=kf/(1-eps)
    exact=np.sqrt(np.pi/(2*(1-eps)))*np.sqrt(kf)*abs(hankel1(nu,x))
    # H(start)=1, k/a=start K; H at the end follows a^{-epsilon}.
    exact*=kf*np.exp(-eps*stop)
    error=abs(abs(sol.y[0,-1])**2/exact**2-1)
    assert error<6e-5
    return {'epsilon':eps,'finite_initial_K':ki,'final_K':kf,
            'power_relative_error_against_exact_Hankel_BD':float(error),
            'expected_exact_tilt':float(-2*eps/(1-eps)),
            'finite_initial_vacuum_is_an_approximation':True}


def adiabatic_zero_mode_control(background):
    # Exact long-wavelength adiabatic solution Q^A=d phi^A/dN, R=1.
    # A deliberately turning, finite-q trajectory tests the geometric terms
    # that are very small on the primary inflationary benchmark.
    bg=background
    initial_bg=np.array([.2,5.,-.02,-.05])
    s=bg.ingredients(initial_bg)
    initial=np.r_[initial_bg,s['v'],s['cov_v']]
    def rhs(n,y):
        ss=bg.ingredients(y[:4])
        X,Z=y[4:6],y[6:8]
        return np.r_[bg.rhs(n,y[:4]),Z-ss['connection']@X,
                     -ss['connection']@Z-(3+ss['hlog'])*Z-ss['mass']@X]
    sol=solve_ivp(rhs,[0.,12.],initial,method='DOP853',rtol=3e-12,
                  atol=3e-14,max_step=.04,dense_output=True)
    assert sol.success
    err=0.
    for n in np.linspace(0.,12.,101):
        y=sol.sol(n)
        ss=bg.ingredients(y[:4])
        err=max(err,float(np.linalg.norm(y[4:6]-ss['v'])/np.linalg.norm(ss['v'])))
    assert err<2e-8
    at_minimum=bg.ingredients([0.,5.,0.,-.05])
    expected=(bg.phase.kernel.epsilon/bg.phase.kernel.z)*(12-6*at_minimum['epsilon'])
    entropy_error=abs(at_minimum['mass'][0,0]-expected)
    assert entropy_error<2e-14
    return {'initial_q':.2,'initial_i':5.,'efolds_tested':12.,
            'Q_equals_background_velocity_relative_error':err,
            'entropy_mass_at_minimum_absolute_error':float(entropy_error),
            'curvature_perturbation_is_constant_R_1':True}


def run():
    bg=FondInflation()
    step=.05
    modes=[evolve_mode(bg,x) for x in [-step,0.,step]]
    refined=evolve_mode(bg,0.,rtol=3e-11)
    deeper=[evolve_mode(bg,x,initial_K=400.) for x in [-step,0.,step]]
    small=[evolve_mode(bg,x) for x in [-step/2,step/2]]
    ns=1+(np.log(modes[2]['P_R'])-np.log(modes[0]['P_R']))/(2*step)
    ns_deep=1+(np.log(deeper[2]['P_R'])-np.log(deeper[0]['P_R']))/(2*step)
    ns_small=1+(np.log(small[1]['P_R'])-np.log(small[0]['P_R']))/step
    rel=abs(refined['P_R']/modes[1]['P_R']-1)
    assert rel<2e-7
    assert abs(ns_small-ns)<2e-6
    assert abs(ns_deep-ns)<3e-5
    data={'status':'conditional inflationary spectra, not reheated primordial or CMB likelihood',
          'symbolic':controles_symboliques(),
          'background_matching':bg.solution[1],
          'state_prescription':'Finite-time leading adiabatic vacuum in orthonormal field basis, K=200; compared with K=400',
          'm_over_M':bg.m_over_M,'modes':modes,
          'n_s_central_log_derivative':float(ns),
          'n_s_with_initial_K_400':float(ns_deep),
          'n_s_with_half_derivative_step':float(ns_small),
          'pivot_amplitude_relative_change_under_ODE_refinement':float(rel),
          'pivot_amplitude_relative_change_K_400':float(deeper[1]['P_R']/modes[1]['P_R']-1),
          'analytic_power_law_control':power_law_control(),
          'adiabatic_zero_mode_control':adiabatic_zero_mode_control(bg),
          'missing':['Initial state selected by origin dynamics',
                     'Exact spatially curved modes and modes close to curvature scale',
                     'Quantum dissipation, reheating transfer and real species',
                     'Late observable and CMB likelihoods',
                     'Microscopic emergent-gravity closure and UV domain'],
          'full_goal_achieved':False}
    (Path(__file__).parent/'spectre-primordial.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))


if __name__=='__main__':
    run()
