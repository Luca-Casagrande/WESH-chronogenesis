"""Audit stored chains, data, and dense benchmark matrices without a surrogate grid."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.special import logsumexp
from cosmology import bbn
from cosmology.likelihood_joint import MODELS,Joint
from cosmology.sprint2_grid import LIMITS,inputs
from cosmology.sampling import _diagnostics

ROOT=Path(__file__).resolve().parents[2]
RESULTS=ROOT/'cosmology/results/sprint2'


def main():
    files=(ROOT/'cosmology/tests/sprint2.sha256').read_text().splitlines()
    for row in files:
        digest,name=row.split('  ',1)
        if sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    print('SHA-256 PASS',len(files),'payload files')
    desi,sn=inputs()
    print('BAO and SN lengths',len(desi.z),len(sn.z))
    for model in MODELS:
        entry=json.loads((RESULTS/(model+'.json')).read_text())
        with np.load(RESULTS/(model+'.npz'),allow_pickle=False) as file:
            rhat,ess=_diagnostics(np.concatenate([file['chains'],file['chain_loglike'][:,:,None]],axis=-1))
            if np.max(rhat)>=1.01 or np.min(ess)<=400:
                raise ArithmeticError(model)
            z=logsumexp(file['logz_reps'])-np.log(len(file['logz_reps']))
            np.testing.assert_allclose(z,entry['logz'],rtol=0,atol=1.e-9)
            np.testing.assert_allclose(file['weights']@file['points'],
                [entry['posterior'][k]['mean'] for k in entry['columns']],rtol=1.e-10)
            print(model,'max rank/folded Rhat %.7f  min bulk ESS %.1f  logZ %.7f'%(rhat.max(),ess.min(),z))
        if model not in LIMITS:
            continue
        with np.load(RESULTS/(model+'_covariance.npz'),allow_pickle=False) as f:
            n=int(f['dimension'])
            M=np.empty((n,n))
            i,j=np.triu_indices(n)
            M[i,j]=M[j,i]=f['upper']
            p=f['p']
            L=cholesky(M,lower=True)
            a=solve_triangular(L[:-1,:-1],f['residual'],lower=True)
            logL=-.5*(a@a+len(a)*np.log(2*np.pi))-np.log(L.diagonal()[:-1]).sum()
            logL+=bbn.loglike(p[1],L[-1,:-1]@a,L[-1,-1],np.sqrt(M[-1,-1]))
            direct=Joint(model)(p,direct=True)[0]
            print('dense replay',n,'logL',logL,'delta vs recomputed',logL-direct)
            np.testing.assert_allclose(logL,direct,rtol=0,atol=2.e-5)
    print('PASS stored-chain diagnostics and dense covariance replay')


if __name__=='__main__':
    main()
