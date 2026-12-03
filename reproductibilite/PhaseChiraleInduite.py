"""Extension microscopique DECLAREE: phase chirale des fermions lourds.

Masses physiques g_i*rho conservees, interaction exp(i*a*gamma5*q).
Calcul local a rho constant, metrique plate, partie paire du determinant.
Le terme cinetique depend du regulateur et d'un contreterme; il ne ferme
ni l'action complete (35), ni son domaine ultraviolet, ni sa cosmologie.
"""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import exp1
import sympy as sp


def matrices():
    zero=np.zeros((2,2),complex)
    ident=np.eye(2,dtype=complex)
    pauli=[np.array([[0,1],[1,0]],complex),
           np.array([[0,-1j],[1j,0]],complex),np.diag([1.,-1.])]
    gamma=[np.block([[zero,-1j*s],[1j*s,zero]]) for s in pauli]
    gamma.append(np.block([[zero,ident],[ident,zero]]))
    g5=gamma[0]@gamma[1]@gamma[2]@gamma[3]
    for i in range(4):
        for j in range(4):
            assert np.max(abs(gamma[i]@gamma[j]+gamma[j]@gamma[i]-
                              (2*np.eye(4) if i==j else 0)))<1e-14
        assert np.max(abs(gamma[i]@g5+g5@gamma[i]))<1e-14
    assert np.max(abs(g5@g5-np.eye(4)))<1e-14
    return gamma,g5


def gamma_controls():
    gamma,g5=matrices()
    gradient=np.array([.2,-.3,.4,.7])
    m=1.3
    charge=-1.
    maximum=0.
    for q in [0.,.3,1.]:
        U=np.cos(q)*np.eye(4)+1j*np.sin(q)*g5
        assert np.max(abs(U.conj().T@U-np.eye(4)))<1e-14
        # E=-i*a*m*gamma^mu*gamma5*exp(i*a*gamma5*q)*partial_mu q
        Ua=np.cos(charge*q)*np.eye(4)+1j*np.sin(charge*q)*g5
        E=-1j*charge*m*sum(g*v for g,v in zip(gamma,gradient))@g5@Ua
        expected=4*charge*charge*m*m*np.dot(gradient,gradient)
        maximum=max(maximum,float(abs(np.trace(E@E)-expected)))
    assert maximum<2e-14
    # Independent trace of the two-pseudoscalar-vertex fermion bubble.
    k=np.array([.2,-.6,.7,.5])
    p=np.array([.1,.3,-.4,.2])
    def numerator(v):
        return m*np.eye(4)-1j*sum(g*x for g,x in zip(gamma,v))
    trace=np.trace(numerator(k)@g5@numerator(k+p)@g5)
    expected=4*(np.dot(k,k+p)+m*m)
    assert abs(trace-expected)<1e-13
    return {'mass_phase_unitary':True,'trace_E_squared_absolute_error':maximum,
            'bubble_trace_absolute_error':float(abs(trace-expected))}


def run():
    # Algebra underlying cancellation of the zero-momentum mass term.
    A,B,p2=sp.symbols('A B p2',real=True)
    num=(A+B-p2)/2
    assert sp.simplify(num/(A*B)-(1/A+1/B)/2+p2/(2*A*B))==0
    kappa=float(sp.log(sp.Rational(27,16))/(16*sp.pi**2))
    rows=[]
    maxerr=0.
    for ell in [2.,5.,10.,100.]:
        masses=[]
        for x in [1.,2.,3.]:
            lower=1/(ell*ell)
            integral=quad(lambda t:np.exp(-x*t)/t,lower,np.inf,
                          epsabs=2e-13,epsrel=2e-13)[0]
            exact=float(exp1(x/(ell*ell)))
            maxerr=max(maxerr,abs(integral-exact))
            # One Dirac fermion with |a|=1, rho=1.
            z=x*exact/(8*np.pi**2)
            # Momentum-dependent bubble after symmetry-preserving cancellation.
            momentum2=1e-5*x
            z_at_p=x/(8*np.pi**2)*quad(
                lambda u:exp1((x+u*(1-u)*momentum2)/(ell*ell)),0.,1.,
                epsabs=1e-13,epsrel=1e-13)[0]
            assert abs(z_at_p/z-1)<1e-5
            masses.append({'mass_squared_over_rho2':x,'E1':exact,
                           'Zq_one_Dirac':float(z),
                           'finite_momentum_to_zero_momentum_ratio':float(z_at_p/z)})
        # Double every complete scalar+Dirac group. Fermion phases +q and -q
        # have equal masses and charges of equal modulus.
        zpair=2*sum(m['Zq_one_Dirac'] for m in masses)
        induced_F_over_rho2=2*kappa
        zeta_q=zpair/induced_F_over_rho2
        rows.append({'Lambda_over_rho':ell,'constituents':masses,
                     'induced_Zq_paired':float(zpair),
                     'F_over_rho2_at_f_1':induced_F_over_rho2,
                     'conditional_zeta_q':float(zeta_q),
                     'Lq_at_q_0_epsilon_0_1':float(zeta_q/1.1)})
    assert maxerr<3e-12
    data={
        'status':'Conditional induced positive local q kinetic term from a NEW chiral mass interaction, not full microscopic closure',
        'new_interaction':'m_i*bar(psi)*exp(i*a_i*gamma5*q)*psi, physical |m_i|=g_i*rho',
        'one_Dirac_local_formula':'Zq_dimensional=a_i^2*m_i^2*E1(m_i^2/Lambda^2)/(8*pi^2)',
        'Euclidean_convention':'W_even=-1/2 Tr ln(D_dagger D); local action +Zq_dimensional*(partial q)^2/2',
        'heat_kernel_trace':'tr(E_gradient^2)=4*a_i^2*m_i^2*(partial q)^2',
        'bubble_check':'Pi(p)=2*a_i^2*m_i^2*p^2*I2(p); constant-q tadpole and bubble cancel',
        'gamma_controls':gamma_controls(),
        'maximum_proper_time_quadrature_E1_error':float(maxerr),
        'paired_charges':[1,-1],
        'sum_charges_for_local_parity_odd_anomaly':0,
        'sum_squared_charges_for_even_kinetic':2,
        'all_complete_groups_duplicated_to_preserve_threshold_sum_rules':True,
        'rows':rows,
        'fixed_Lambda_derivative':'d Zq_dimensional / d ln Lambda = a_i^2*m_i^2*exp(-m_i^2/Lambda^2)/(4*pi^2)',
        'Zq_requires_renormalization_as_Lambda_goes_to_infinity':True,
        'rho_is_constant_in_this_local_calculation':True,
        'Lambda_over_rho_rows_are_local_ratios_not_a_dynamical_regulator_prescription':True,
        'not_derived':['Renormalized kinetic coefficient independent of UV matching',
                       'Renormalized rho-q action and cosmological matching','The xi_i(q)R interactions and Einstein potential',
                       'Matter-clock interpretation of the chiral angle','Full anomaly, gravity-loop and UV completion',
                       'Cosmological background and perturbations of this extended microscopic action'],
        'old_benchmarks_cannot_be_imported_as_predictions_of_this_extension':True,
        'full_goal_achieved':False}
    (Path(__file__).parent/'phase-chirale-induite.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))


if __name__=='__main__':
    run()
