"""Test microscopique restreint de la fermeture effective (35).

Determinant des champs lourds gaussiens a metrique fixee, masses g_i*rho,
q present seulement dans xi_i(q)*R. Mesure et conditions au bord independantes
de q. Pas de boucle du graviton ni contreterme cinetique q ajoute a la main.
Le resultat ne constitue pas un theoreme contre toute gravite emergente.
"""
import json
from pathlib import Path
import numpy as np
import sympy as sp


def run():
    q=sp.symbols('q',real=True)
    f,p,zs,zq=sp.symbols('f p zeta_s zeta_q',positive=True)
    g=sp.Matrix([[6+zs/f,3*p/f],[3*p/f,zq/f+sp.Rational(3,2)*(p/f)**2]])
    det=6*zq/f+zs*zq/f**2+sp.Rational(3,2)*zs*p*p/f**3
    ell=zq/f+3*zs*p*p/(2*f*f*(6*f+zs))
    assert sp.factor(g.det()-det)==0
    assert sp.factor(g[1,1]-g[0,1]**2/g[0,0]-ell)==0
    bare_q=ell.subs(zq,0)
    beta2=sp.factor((p/(2*f))**2/bare_q)
    assert sp.factor(beta2-(f/zs+sp.Rational(1,6)))==0
    gamma=-4*beta2/(1+2*beta2)
    assert sp.factor(-gamma-sp.Rational(1,2)-3*f/(2*f+sp.Rational(4,3)*zs))==0
    # Operator independence, before any expansion in derivatives.
    R,momentum2,rho=sp.symbols('R momentum2 rho',real=True)
    eps=sp.symbols('epsilon',positive=True)
    fq=1+eps*sp.cos(q)**2
    operators=[]
    for mass2,weight in zip([1,2,3],[1,-2,1]):
        xi=(1-fq*weight)/4
        operator=momentum2+rho*rho*mass2+xi*R
        assert sp.diff(operator,q).subs(R,0)==0
        assert sp.diff(operator,q,2).subs(R,0)==0
        assert not operator.subs(R,0).has(q)
        operators.append(str(operator.subs(R,0)))
    # A universal mass factor h(q) adds only one material scale X=rho*h(q).
    dh,h,k=sp.symbols('dh h K',real=True)
    one_scale_metric=k*sp.Matrix([[h*h,h*rho*dh],[h*rho*dh,rho*rho*dh*dh]])
    assert sp.factor(one_scale_metric.det())==0
    # Near q=0, no Z_q: L_q ~ const*q^2, canonical coupling stays finite.
    fp=sp.diff(fq,q)
    eq=bare_q.subs({f:fq,p:fp})
    coefficient=sp.simplify(sp.limit(eq/q**2,q,0))
    expected=6*zs*eps**2/((1+eps)**2*(6*(1+eps)+zs))
    assert sp.simplify(coefficient-expected)==0
    rows=[]
    for qq in [.1,.01,.001,0.]:
        ff=float(fq.subs({q:qq,eps:.1}))
        pp=float(fp.subs({q:qq,eps:.1}))
        values=[]
        for zzq in [0.,1.]:
            mat=np.array(g.subs({f:ff,p:pp,zs:1.,zq:zzq})).astype(float)
            e=np.linalg.eigvalsh(mat)
            L=float(ell.subs({f:ff,p:pp,zs:1.,zq:zzq}))
            beta=None if L==0 else float((-pp/(2*ff))/np.sqrt(L))
            values.append({'zeta_q':zzq,'eigenvalues':e.tolist(),'L_q':L,
                           'beta_effective':beta,
                           'gamma_minus_one_if_massless_unscreened':None if beta is None else float(-4*beta**2/(1+2*beta**2))})
        rows.append({'q':qq,'cases':values})
    data={
        'status':'Restricted obstruction to deriving the assumed q kinetic term from the proposed Gaussian heavy sector',
        'flat_operator_q_independence':True,
        'flat_operators':operators,
        'loop_order':'Exact Gaussian matter determinant; not quantum gravity or a complete microscopic theory',
        'q_only_enters_through':'xi_i(q)*R',
        'flat_two_derivative_Z_q_from_this_determinant':0,
        'Z_rho_value_not_derived':True,
        'Einstein_kinetic_determinant':str(det),
        'diagonal_L_q':str(ell),
        'no_Z_q_L_q_near_minimum_coefficient':str(coefficient),
        'no_Z_q_beta_squared_on_punctured_branch':str(beta2),
        'no_Z_q_beta_squared_lower_bound':1/6,
        'no_Z_q_gamma_minus_one_upper_bound_if_massless_unscreened':-.5,
        'at_minimum_no_Z_q':'Rank one quadratic kinetic matrix; Gaussian propagating-q approximation is not available',
        'common_mass_factor_flat_kinetic_rank_at_most':1,
        'numerical_cases':rows,
        'assumptions':['Fixed metric during matter integration','q-independent measure and boundary conditions',
                       'No independent q kinetic counterterm','For PPN corollary: positive Z_rho, positive F, massless unscreened scalar away from the endpoint'],
        'not_excluded':['Independent physical q interactions or kinetic input','Gravity loops and other quantum completions',
                        'Massive or screened regimes after a new derivation','A separately defined constrained GR endpoint branch'],
        'effect_on_previous_predictions':'They remain conditional on the explicit positive Z_q postulate; they are not predictions of this determinant alone',
        'full_goal_achieved':False}
    (Path(__file__).parent/'cinetique-induite.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))


if __name__=='__main__':
    run()
