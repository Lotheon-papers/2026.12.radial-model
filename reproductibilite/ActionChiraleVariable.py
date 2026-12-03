"""Action locale paire du secteur lourd, a deux derivees, rho variable.

Metrique exterieure, coupure de temps propre CONSTANTE, sans bord.
Le potentiel de boucle s'annule dans les groupes degeneres (4 reels+Dirac).
Les coefficients reguliers ne sont pas des predictions renormalisees UV.
"""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import exp1
import sympy as sp
from PhaseChiraleInduite import matrices


def trace_control():
    gamma, g5 = matrices()
    dm = np.array([.3, -.2, .5, .1])
    dq = np.array([-.4, .7, .2, -.3])
    maximum = 0.
    mixed = 0.
    for q in [0., .3, 1.1]:
        for charge in [-1., 1.]:
            m = 1.3
            U = np.cos(charge*q)*np.eye(4)+1j*np.sin(charge*q)*g5
            Er = -sum(g*v for g, v in zip(gamma, dm))@U
            Eq = -1j*charge*m*sum(g*v for g, v in zip(gamma, dq))@g5@U
            expected = 4*(dm@dm+charge**2*m**2*(dq@dq))
            maximum = max(maximum, float(abs(np.trace((Er+Eq)@(Er+Eq))-expected)))
            mixed = max(mixed, float(abs(np.trace(Er@Eq+Eq@Er))))
    assert maximum < 3e-14 and mixed < 3e-14
    return {'trace_E_squared_absolute_error': maximum,
            'mixed_trace_absolute_error': mixed}


def run():
    # Integrated heat trace e^(-t X) [t^2 E1^2/2-t^3 (dX)^2/12].
    # X=m^2, tr_spin I=4. W_D=+1/2 int dt/t Tr exp(-t Ddag D).
    # The second term must be retained for varying rho.
    e, h = sp.symbols('E1 exp_minus_x', real=True)
    pi = sp.pi
    K_D = e/(8*pi**2)-h/(12*pi**2)
    K_S = h/(48*pi**2)
    K_Q = e/(8*pi**2)
    assert sp.simplify(K_D+4*K_S-K_Q) == 0
    rho, F, Z, Fr, Fq = sp.symbols('rho F Z Fr Fq', positive=True)
    # Einstein metric: G=K/F+(3/2) dln F tensor dln F.
    Grr = Z/F+sp.Rational(3, 2)*(Fr/F)**2
    Grq = sp.Rational(3, 2)*Fr*Fq/F**2
    Gqq = Z*rho**2/F+sp.Rational(3, 2)*(Fq/F)**2
    det_expected = Z**2*rho**2/F**2+3*Z*(Fq**2+rho**2*Fr**2)/(2*F**3)
    assert sp.simplify(Grr*Gqq-Grq**2-det_expected) == 0
    kappa = float(sp.log(sp.Rational(27, 16))/(16*pi**2))
    weights = np.array([1., -2., 1.])
    xs = np.array([1., 2., 3.])
    bubble_errors = []
    rows = []
    for ell in [2., 5., 10., 100.]:
        local_z = 2*np.sum(xs*exp1(xs/ell**2))/(8*np.pi**2)
        # Stable positive representation, rho=1. All groups are doubled.
        fint = quad(lambda t: np.exp(-t)*(-np.expm1(-t))**2/t**2,
                    1/ell**2, np.inf, epsabs=2e-13, epsrel=2e-13)[0]
        fco = 2*fint/(16*np.pi**2)
        direct = 2*np.sum(weights*(ell**2*np.exp(-xs/ell**2)-xs*exp1(xs/ell**2)))/(16*np.pi**2)
        assert abs(fco-direct) < 3e-12
        # Derivative of finite-cutoff F0(rho), at rho=1, fixed Lambda=ell.
        fp = -4*np.sum(weights*xs*exp1(xs/ell**2))/(16*np.pi**2)
        # Z derivative at fixed Lambda is nonzero: no exact scale current.
        zp = -np.sum(xs*np.exp(-xs/ell**2))/(2*np.pi**2)
        dstep = 1e-4
        def z_at(s):
            return 2*np.sum(xs*exp1(xs*np.exp(2*s)/ell**2))/(8*np.pi**2)
        z_fd = (z_at(dstep)-z_at(-dstep))/(2*dstep)
        assert abs(zp-z_fd) < 3e-9
        min_eigen = np.inf
        for q in np.linspace(-np.pi, np.pi, 81):
            f = 1+.1*np.cos(q)**2
            fq = -.1*np.sin(2*q)
            FF, FFp, FFq = fco*f, fp*f, fco*fq
            metric = local_z/FF*np.eye(2)+1.5*np.outer([FFp, FFq], [FFp, FFq])/FF**2
            min_eigen = min(min_eigen, float(np.linalg.eigvalsh(metric)[0]))
        assert local_z > 0 and fco > 0 and min_eigen > 0
        for x in xs:
            # Independent small-p bubble derivative; I2'(0) from quadrature.
            def I2(p2):
                return quad(lambda u: exp1((x+u*(1-u)*p2)/ell**2),
                            0., 1., epsabs=2e-13, epsrel=2e-13)[0]/(16*np.pi**2)
            step = 1e-3*x
            # Central differences around p2=0: analytic below threshold.
            dI = (I2(step)-I2(-step))/(2*step)
            kd_bubble = 2*I2(0)+8*x*dI
            ks_bubble = -2*x*dI
            kd = exp1(x/ell**2)/(8*np.pi**2)-np.exp(-x/ell**2)/(12*np.pi**2)
            ks = np.exp(-x/ell**2)/(48*np.pi**2)
            bubble_errors.extend([abs(kd_bubble-kd), abs(ks_bubble-ks)])
        rows.append({'Lambda_over_rho_at_evaluation': ell,
                     'Z_rho_equals_Z_q_paired': float(local_z),
                     'F_finite_cutoff_over_rho2_f': float(fco),
                     'F_finite_over_F_infinite_cutoff': float(fco/(2*kappa)),
                     'dZ_dlnrho_at_fixed_Lambda': float(zp),
                     'zeta_using_F_infinite_cutoff_reference': float(local_z/(2*kappa)),
                     'zeta_using_same_finite_cutoff_F': float(local_z/fco),
                     'minimum_Einstein_metric_eigenvalue_over_tested_q': min_eigen})
    assert max(bubble_errors) < 2e-10
    data = {
        'scope': 'Local even one-loop heavy-sector action to two derivatives; fixed proper-time cutoff, smooth massive backgrounds, no boundary, external metric',
        'gamma_controls': trace_control(),
        'one_Dirac_K_dm_squared': '[E1(x)-(2/3)exp(-x)]/(8*pi^2)',
        'one_real_scalar_K_dm_squared': 'exp(-x)/(48*pi^2)',
        'one_Dirac_K_dq_squared': 'a^2*m^2*E1(x)/(8*pi^2)',
        'four_real_scalars_plus_one_Dirac_radial_coefficient': 'E1(x)/(8*pi^2)',
        'paired_total_Z_rho_equals_Z_q': True,
        'mixed_Jordan_kinetic_coefficient': 0,
        'regulated_one_loop_potential_for_degenerate_complete_groups': 0,
        'F_infinite_cutoff': '2*kappa*rho^2*f(q)',
        'F_finite_cutoff': '2*f/(16*pi^2)*sum_i w_i[Lambda^2*exp(-x_i)-g_i^2*rho^2*E1(x_i)]',
        'positive_F_integral': '2*f*rho^2/(16*pi^2)*integral_from_rho2_over_Lambda2_inf exp(-u)*(1-exp(-u))^2/u^2 du',
        'Einstein_metric_determinant': str(det_expected),
        'positive_Einstein_metric_under_F_Z_positive': True,
        'maximum_bubble_kinetic_coefficient_absolute_error': float(max(bubble_errors)),
        'rows': rows,
        'large_cutoff_dZ_dlnrho': float(-3/np.pi**2),
        'renormalized_example': 'Z_R(rho)=Z_R(rho_ref)-(3/pi^2)*ln(rho/rho_ref), at this one-loop order after common kinetic subtraction',
        'constant_Z_and_exact_sigma_shift_current_follow_from_this_fixed_cutoff_calculation': False,
        'old_constant_Z_cosmologies_are_predictions_of_this_action': False,
        'limitations': ['Regulator and kinetic counterterm matching are physical inputs',
                        'No gravitational loops or UV completion',
                        'xi_i(q)R is still an input; no potential V0 is generated',
                        'Two-derivative positivity is not global nonlinear or UV stability',
                        'No matter-clock identification of q',
                        'No cosmological solution or likelihood of this running-coefficient action'],
    }
    (Path(__file__).parent/'action-chirale-variable.json').write_text(json.dumps(data, indent=2)+'\n')
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    run()
