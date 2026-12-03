"""Contrôle BAO restreint, avec covariance DESI publique conservée exactement.

Le profil analytique du paramètre q=c/(H_J0*r_d) ne détermine ni H0 ni rd
séparément. Ce test n'inclut ni AP 2026, ni CMB, ni supernovae, ni croissance.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

from modele_scalaire import FondScalaire


ROOT = Path(__file__).resolve().parent
DATA = ROOT/'donnees/desi_dr2_bao_2025'


def load_data():
    manifest = json.loads((DATA/'provenance.json').read_text())
    for name, info in manifest['files'].items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest() == info['sha256']
    rows = np.loadtxt(DATA/'desi_gaussian_bao_ALL_GCcomb_mean.txt',dtype=str,skiprows=1)
    cov = np.loadtxt(DATA/'desi_gaussian_bao_ALL_GCcomb_cov.txt')
    assert rows.shape == (13,3) and cov.shape == (13,13)
    assert np.allclose(cov,cov.T,rtol=0,atol=1e-14)
    np.linalg.cholesky(cov)
    return rows[:,0].astype(float),rows[:,1].astype(float),rows[:,2],cov


Z, OBS, TYPE, COV = load_data()
PRECISION = np.linalg.inv(COV)


def vector_from_distances(dm,dh):
    dv = (Z*dm*dm*dh)**(1/3)
    return np.where(TYPE=='DM_over_rs',dm,
                    np.where(TYPE=='DH_over_rs',dh,dv))


def gr_shape(mu_m, mu_r=9e-5):
    def e(z):
        return np.sqrt(mu_m*(1+z)**3+mu_r*(1+z)**4+1-mu_m-mu_r)
    dm = np.array([quad(lambda zz:1/e(zz),0,z,
                         epsabs=2e-11,epsrel=2e-11)[0] for z in Z])
    return vector_from_distances(dm,1/e(Z))


def profile_q(shape):
    q = float(shape@PRECISION@OBS/(shape@PRECISION@shape))
    residual = q*shape-OBS
    return q,float(residual@PRECISION@residual)


def run():
    fit = minimize_scalar(lambda mm:profile_q(gr_shape(mm))[1],
                          bounds=(0.1,0.5),method='bounded',
                          options={'xatol':1e-10})
    if not fit.success:
        raise RuntimeError(fit.message)
    mu_m = float(fit.x)
    qgr,chi_gr = profile_q(gr_shape(mu_m))
    # Restricted alternatives: empty Milne (flat spacetime in expanding
    # hyperbolic slicing) and pure flat de Sitter. These are comparison models,
    # not assertions about every possible origin or bounce model.
    milne_shape=vector_from_distances(np.sinh(np.log1p(Z)),1/(1+Z))
    de_sitter_shape=vector_from_distances(Z,np.ones_like(Z))
    milne_q,milne_chi=profile_q(milne_shape)
    ds_q,ds_chi=profile_q(de_sitter_shape)
    benchmarks = []
    for beta in [0.,1e-4,1e-3,2e-3,1e-2]:
        model = FondScalaire(beta=beta,mu_m=mu_m)
        shape = vector_from_distances(*model.distances(Z))
        q,value = profile_q(shape)
        diagnostics = model.diagnostics()
        # A local reference test, NOT a global multi-probe constraint.
        cassini_sigma = (diagnostics['gamma_minus_one']-2.1e-5)/2.3e-5
        benchmarks.append(dict(
            **diagnostics, q_bao=q,chi2_bao=value,
            delta_chi2_at_reference_mu_m=value-chi_gr,
            max_fractional_BAO_shape_change=float(np.max(abs(shape/gr_shape(mu_m)-1))),
            cassini_residual_in_sigma=cassini_sigma,
            mu_m_refitted=False,
        ))
    # At beta=0 the independent quadrature and ODE implement the same theory.
    assert abs(benchmarks[0]['chi2_bao']-chi_gr)<2e-6
    result = dict(
        data='DESI DR2 BAO 2025, 13 measurements and full provided covariance',
        scope='partial background check; not a current full observational validation',
        reference_GR=dict(mu_m=mu_m,q=qgr,chi2=chi_gr,
                          nominal_dof=11,
                          gaussian_goodness_of_fit_p=float(chi2.sf(chi_gr,11)),
                          fitted_parameters=['mu_m','q=c/(H_J0*r_d)'],
                          fixed_mu_r=9e-5),
        benchmarks=benchmarks,
        rejected_restricted_alternatives=dict(
            empty_Milne=dict(q=milne_q,chi2=milne_chi,nominal_dof=12),
            pure_flat_de_Sitter=dict(q=ds_q,chi2=ds_chi,nominal_dof=12),
            caveat='Does not reject all bounce, radial or asymptotic-horizon models',
        ),
        missing=['SN likelihood and scalar-dependent source luminosity',
                 'CMB acoustic peaks and lensing','BBN abundances',
                 'growth and matter power spectra','massive neutrinos',
                 'AP 2026 with joint covariance (not independent of Ly-alpha BAO)',
                 'binary pulsars and full local-gravity inference',
                 'microscopic emergence of the tensor gravitational sector'],
    )
    (ROOT/'resultats.json').write_text(json.dumps(result,indent=2)+'\n')
    with (ROOT/'predictions_bao.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['z','observable','measurement','sigma','GR_best_fit',
                         'scalar_beta_1e-4_reference'])
        scalar = FondScalaire(beta=1e-4,mu_m=mu_m)
        shape = vector_from_distances(*scalar.distances(Z))
        qscalar,_=profile_q(shape)
        for i in range(len(Z)):
            writer.writerow([Z[i],TYPE[i],OBS[i],np.sqrt(COV[i,i]),
                             qgr*gr_shape(mu_m)[i],qscalar*shape[i]])
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
