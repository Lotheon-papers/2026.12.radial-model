"""Reconstruction conventionnelle de w_DE a partir du fond materiel tardif.

G_ref=1/(8*pi*M^2), C(today)=1; poussiere et radiation materielles conservees.
Ce n'est ni le w du potentiel Einstein, ni une vraisemblance DESI/CMB/SN.
Les conditions tardives de ce banc ne sont pas celles de la branche primordiale.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from DynamiqueUniverselle import FondUniversel


def diagnostics(qi,rtol=2e-12):
    bg=FondUniversel(q_initial=qi,mu_m=.29714363711483893,rtol=rtol)
    s=bg.solution
    rows=[]
    for z in [0.,.5,1.,2.]:
        def redshift_residual(n):
            q=s['integration'].sol(n)[0]
            return n+s['norm']-.5*np.log(bg.geometry(q)[0])+np.log1p(z)
        n=0. if z==0 else brentq(redshift_residual,bg.n_initial,0.,xtol=2e-14)
        q,v,distance=s['integration'].sol(n)
        f,L,Lp,b,bp,beta,by=bg.geometry(q)
        C,m,r,e2,h,vp=bg.ingredients(n,q,v,s['norm'])
        B=b*v
        Bp=bp*v*v+b*vp
        H=np.sqrt(e2)*(1+B)/C
        slope=(h+Bp/(1+B)-B)/(1+B)
        Om=bg.mu_m*(1+z)**3/s['hj0']**2
        Or=bg.mu_r*(1+z)**4/s['hj0']**2
        Ej2=(H/s['hj0'])**2
        de=Ej2-Om-Or
        derivative=2*Ej2*slope+3*Om+4*Or
        assert de>0
        w=-1-derivative/(3*de)
        rows.append({'redshift_J':z,'rho_DE_eff_over_3M2HJ02':float(de),
                     'w_DE_eff':float(w),'w_DE_eff_plus_1':float(w+1),
                     'HJ_over_HJ0':float(np.sqrt(Ej2))})
    return {'q_initial':qi,'samples':rows,
            'PPN_gamma_minus_one_today':bg.diagnostics()['gamma_minus_one'],
            'global_observational_validation':False}


def run():
    rows=[diagnostics(q) for q in [0.,.01,.1]]
    err=max(abs(x['w_DE_eff_plus_1']) for x in rows[0]['samples'])
    assert err<2e-12
    refined=diagnostics(.01,rtol=3e-13)
    refinement=max(abs(a['w_DE_eff']-b['w_DE_eff']) for a,b in
                   zip(rows[1]['samples'],refined['samples']))
    assert refinement<1e-10
    data={'status':'Effective dark-energy reconstruction in a declared GR reference split, not an observational fit',
          'G_reference':'1/(8*pi*M^2), tensor reference at C(today)=1; not a claim that G_cav is constant',
          'definition':'rho_DE_eff/(3M^2)=HJ^2-rho_mJ/(3M^2)-rho_rJ/(3M^2)',
          'w_definition':'-1-(1/3)*dln(rho_DE_eff)/dln(aJ)',
          'late_Einstein_potential_is_constant':True,
          'material_HJ_and_effective_w_need_not_be_LCDM':True,
          'GR_limit_max_abs_w_plus_1':float(err),
          'weak_case_w_refinement_absolute_change':float(refinement),
          'benchmarks':rows,
          'not_computed':['DESI plus SN plus CMB joint likelihood','CMB photon and neutrino transfer','Primordial-to-late matching'],
          'full_goal_achieved':False}
    (Path(__file__).parent/'energie-noire-effective.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))


if __name__=='__main__':
    run()
