"""Derive statique locale de G_cav dans le banc tardif a couplage variable.

Comparaison de reference avec une estimation LLR publiee en 2021,
pas une reanalyse des observations lunaires ou du mecanisme de screening.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import sympy as sp
from DynamiqueUniverselle import FondUniversel


def value_at_aJ(bg,a):
    s=bg.solution
    if a==1.:
        n=0.
    else:
        def res(n):
            q=s['integration'].sol(n)[0]
            return n+s['norm']-.5*np.log(bg.geometry(q)[0])-np.log(a)
        n=brentq(res,bg.n_initial,0.,xtol=2e-14)
    q,v,_d=s['integration'].sol(n)
    f,L,Lp,b,bp,beta,by=bg.geometry(q)
    C,m,r,e2,h,vp=bg.ingredients(n,q,v,s['norm'])
    return C*C*(1+2*beta*beta)


def run():
    N=sp.symbols('N',real=True)
    C=sp.Function('C')(N); beta=sp.Function('beta')(N)
    exact=sp.diff(sp.log(C*C*(1+2*beta**2)),N)
    formula=2*sp.diff(C,N)/C+4*beta*sp.diff(beta,N)/(1+2*beta**2)
    assert sp.simplify(exact-formula)==0
    h0_per_year=68.43/(3.0856775814913673e19)*31557600
    llr_centre=-5e-15
    llr_sigma=9.6e-15
    rows=[]
    for qi in [0.,.01,.1]:
        bg=FondUniversel(q_initial=qi,mu_m=.29714363711483893)
        s=bg.solution
        beta0=s['beta'][-1]
        beta_N=s['by'][-1]*np.sqrt(s['ell'][-1])*s['v'][-1]
        B=s['bn'][-1]
        simple=2*B/(1+B)
        extra=4*beta0*beta_N/((1+2*beta0**2)*(1+B))
        total=simple+extra
        assert abs(total-bg.diagnostics()['Gcav_drift_today_per_HJ'])<1e-20
        # Second-order backward derivative in ln aJ at today; independently
        # evaluates C^2(1+2beta^2), not the analytic drift expression.
        step=1e-3
        logs=[np.log(value_at_aJ(bg,np.exp(-i*step))) for i in [0,1,2]]
        fd=(3*logs[0]-4*logs[1]+logs[2])/(2*step)
        assert abs(fd-total)<2e-10
        prediction=total*h0_per_year
        rows.append({'q_initial':qi,'full_dlnGcav_per_HJ':float(total),
                     'naive_2dlnC_per_HJ':float(simple),'coupling_derivative_term_per_HJ':float(extra),
                     'full_drift_per_year':float(prediction),
                     'finite_difference_absolute_error_per_HJ':float(abs(fd-total)),
                     'LLR_2021_reference_residual_in_sigma':float((prediction-llr_centre)/llr_sigma),
                     'within_central_2sigma_LLR_reference':bool(abs(prediction-llr_centre)<=2*llr_sigma)})
    data={'status':'Local weak-field long-range unscreened reference comparison, not a lunar ephemeris likelihood',
          'Gcav':'G_star*C^2*(1+2*beta_eff^2)',
          'full_log_derivative_per_HJ':'[2B+4 beta beta_N/(1+2 beta^2)]/(1+B)',
          'H0_calibration_km_s_Mpc':68.43,'H0_per_Julian_year':float(h0_per_year),
          'LLR_reference':{'year':2021,'mean_per_year':llr_centre,'reported_error_per_year':llr_sigma,
                           'url':'https://doi.org/10.3390/universe7020034',
                           'not_a_claim_to_use_every_latest_constraint':True},
          'benchmarks':rows,
          'limitations':['Weak self-gravity and no screening assumed','Cosmological scalar boundary value used locally',
                         'No joint orbital fit, sensitivities or nuisance covariance','Late benchmark not matched to primordial extension'],
          'full_goal_achieved':False}
    (Path(__file__).parent/'derive-gravitation.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))


if __name__=='__main__':
    run()
