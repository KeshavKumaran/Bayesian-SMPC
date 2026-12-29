"""Independent vectorized fixed-linear-model coverage check, with batched MC errors."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import norm
from src.environment import T, SIGMAS, PRIOR
from src.references import window
from src.mpc import MPC


def main():
    rng = np.random.default_rng(6071)
    n, groups, H, dt = 100000, 50, 20, .1
    reference, controls, faces, bounds = window("straight", 0, H, dt)
    engine = MPC(H,dt,.05,4,"osqp")
    rows = []
    for p in (.05, PRIOR[1], .85):
        # Independent closed form for a two-state chain.
        probs = PRIOR[1] + (p-PRIOR[1])*(1-T[0,1]-T[1,0])**np.arange(H)
        noise = (1-probs[:,None,None])*SIGMAS[0]+probs[:,None,None]*SIGMAS[1]
        forecast = engine.solve(reference[0],controls[0],reference,controls,
                                faces,bounds,noise)["covariance"]
        state = np.zeros((n,5))
        slippery = rng.random(n)<p
        for i in range(1,H+1):
            z = rng.normal(size=(n,2))
            w = z * np.sqrt(SIGMAS.diagonal(axis1=1,axis2=2)[slippery.astype(int)])
            # Errors about straight reference under prescribed zero control.
            state[:,0] += dt*state[:,3]
            state[:,1] += dt*reference[0,3]*state[:,2]
            state[:,2] += dt*state[:,4]
            state[:,3:] += dt*w
            slippery = rng.random(n)<np.where(slippery,T[1,1],T[0,1])
            if i not in (1,5,10,20):
                continue
            P = forecast[i]
            cov = np.cov(state.T)
            batches = state.reshape(groups,-1,5)
            cov_se = np.std([np.cov(block.T) for block in batches],axis=0,ddof=1)/np.sqrt(groups)
            mean_se = np.sqrt(cov.diagonal()/n)
            for j,label in [(1,"lateral_m"),(3,"speed_mps")]:
                if P[j,j]==0:
                    continue
                hits = np.count_nonzero(state[:,j]>norm.isf(.05)*np.sqrt(P[j,j]))
                freq = hits/n
                z95 = norm.isf(.025)
                center = (freq+z95**2/(2*n))/(1+z95**2/n)
                rad = z95*np.sqrt(freq*(1-freq)/n+z95**2/(4*n**2))/(1+z95**2/n)
                rows.append(dict(p0=p,h=i,component=label,n=n,mean_pred=0,
                    mean_emp=state[:,j].mean(),mean_se=mean_se[j],var_pred=P[j,j],
                    var_emp=cov[j,j],var_se=cov_se[j,j],
                    covariance_relative_frobenius=np.linalg.norm(cov-P)/np.linalg.norm(P),
                    max_covariance_z=np.max(abs(cov-P)/np.maximum(1e-15,cov_se)),
                    nominal_risk=.05,empirical_risk=freq,low=center-rad,high=center+rad))
    out = Path(__file__).resolve().parent/"docs/monte_carlo.csv"
    with out.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("rows",len(rows),"coverage extremes",min(r["empirical_risk"] for r in rows),
          max(r["empirical_risk"] for r in rows),"max relative covariance error",
          max(r["covariance_relative_frobenius"] for r in rows))


if __name__=="__main__":
    main()
