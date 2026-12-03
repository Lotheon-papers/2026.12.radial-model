"""Banc d'essai scalaire-tenseur, et non théorie achevée de gravité émergente.

Unités c=hbar=1 dans l'évolution. Le potentiel constant V est un choix explicite
de contrôle, pas une conséquence des postulats. Le son rd est laissé libre dans
les tests BAO : aucune validation de la physique pré-recombinaison n'en résulte.
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


@dataclass
class FondScalaire:
    beta: float = 1e-4
    mu_m: float = 0.3
    mu_r: float = 9e-5
    n_initial: float = -18.420680743952367  # a_E = 10^-8
    rtol: float = 2e-12
    atol: float = 2e-14
    points: int = 5001

    def __post_init__(self):
        if not (0 < self.mu_m < 1 and 0 <= self.mu_r < 1 - self.mu_m):
            raise ValueError('Densités de référence non admissibles')
        if abs(self.beta) > 0.01:
            raise ValueError('Ce banc est limité à |beta| <= 0.01')
        self.v0 = 1 - self.mu_m - self.mu_r

    def ingredients(self, n, y, x):
        c = np.exp(self.beta * y)
        matter = self.mu_m * np.exp(-3*n) * c
        radiation = self.mu_r * np.exp(-4*n)
        e2 = (matter + radiation + self.v0) / (1-x*x/6)
        hprime_h = -(3*matter+4*radiation)/(2*e2) - x*x/2
        xprime = -(3+hprime_h)*x - 3*self.beta*matter/e2
        return c, matter, radiation, e2, hprime_h, xprime

    def rhs(self, n, state):
        y, x, _distance = state
        c, _m, _r, e2, _hp, xp = self.ingredients(n, y, x)
        # d chi/dN_E = -1/(a_E E_E), integrates future light-cone distance.
        return [x, xp, -np.exp(-n)/np.sqrt(e2)]

    def integrate(self, y_initial, dense=False):
        result = solve_ivp(
            self.rhs, [self.n_initial, 0.0], [y_initial, 0.0, 0.0],
            method='DOP853', rtol=self.rtol, atol=self.atol,
            dense_output=dense, max_step=0.1,
        )
        if not result.success:
            raise RuntimeError(result.message)
        return result

    @cached_property
    def solution(self):
        # C(today)=1 is imposed by shooting phi(today)=0. Initial velocity x=0
        # in radiation domination is a declared physical initial condition.
        yi = brentq(lambda y: self.integrate(y).y[0,-1], -10., 10.,
                    xtol=2e-12, rtol=2e-12)
        result = self.integrate(yi, dense=True)
        n = np.linspace(self.n_initial, 0., self.points)
        y, x, distance = result.sol(n)
        c, m, r, e2, hp, xp = self.ingredients(n, y, x)
        physical_a = c * np.exp(n)
        physical_h = np.sqrt(e2)*(1+self.beta*x)/c
        if not np.all(np.diff(physical_a) > 0):
            raise RuntimeError('Branche Jordan non monotone')
        if np.max(abs(x)) >= np.sqrt(6):
            raise RuntimeError('Dénominateur Friedmann non physique')
        h0 = physical_h[-1]
        z = 1/physical_a - 1
        # Same null conformal distance, converted to physical H_J0 units.
        dm = (distance-distance[-1])*h0
        # d ln H_J / d ln a_J, computed from the exact conformal relation.
        hj_log_derivative = (hp + self.beta*xp/(1+self.beta*x)
                             - self.beta*x)/(1+self.beta*x)
        accel_j = physical_h**2*(1+hj_log_derivative)
        return dict(n=n, y=y, x=x, c=c, matter=m, radiation=r, e2=e2,
                    hp=hp, xp=xp, a=physical_a, h=physical_h/h0,
                    h0=h0, z=z, dm=dm, accel_j=accel_j,
                    y_initial=yi, integration=result)

    def distances(self, z):
        s = self.solution
        z = np.atleast_1d(np.asarray(z,dtype=float))
        if np.min(z) < 0 or np.max(z) > s['z'][0]:
            raise ValueError('Redshift hors domaine intégré')
        dense = s['integration'].sol
        dm, dh = [], []
        for zz in z:
            if zz == 0:
                n = 0.
            else:
                n = brentq(lambda nn: nn+self.beta*dense(nn)[0]+np.log1p(zz),
                           self.n_initial,0.,xtol=2e-14,rtol=2e-14)
            y,x,distance = dense(n)
            c,_m,_r,e2,_hp,_xp = self.ingredients(n,y,x)
            hj = np.sqrt(e2)*(1+self.beta*x)/c
            dm.append((distance-s['integration'].y[2,-1])*s['h0'])
            dh.append(s['h0']/hj)
        return np.array(dm), np.array(dh)

    def diagnostics(self, h0_km_s_mpc=67.4):
        s = self.solution
        hp0 = s['hp'][-1]
        x0 = s['x'][-1]
        xp0 = s['xp'][-1]
        # G_cav = G_* C^2 (1+2 beta^2), for a long-range unscreened scalar.
        gdot_over_g_per_hj = 2*self.beta*x0/(1+self.beta*x0)
        seconds_per_year = 365.25*86400
        mpc_km = 3.0856775814913673e19
        h0_per_year = h0_km_s_mpc/mpc_km*seconds_per_year
        gamma_minus_one = -4*self.beta**2/(1+2*self.beta**2)
        q0 = -1-(hp0+self.beta*xp0/(1+self.beta*x0)
                 -self.beta*x0)/(1+self.beta*x0)
        return dict(beta=self.beta, mu_m=self.mu_m, mu_r=self.mu_r,
                    potential_constant_coefficient=self.v0,
                    x0=float(x0), q0=float(q0),
                    gamma_minus_one=gamma_minus_one,
                    scalar_to_tensor_force=2*self.beta**2,
                    gdot_over_g_per_year=float(gdot_over_g_per_hj*h0_per_year),
                    ruler_growth_per_hj=float(-self.beta*x0/(1+self.beta*x0)),
                    C_initial=float(s['c'][0]), C_today=float(s['c'][-1]),
                    G_initial_over_G_today=float((s['c'][0]/s['c'][-1])**2),
                    HJ0_over_Hstar=float(s['h0']),
                    Omega_m_from_F0_HJ0=float(self.mu_m/s['h0']**2),
                    coverage='background only; no CMB/BBN/structure likelihood')
