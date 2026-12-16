"""Source-observation integral operating-relation consistency, not a cycle ODE."""
import numpy as np
import torch
from scipy.optimize import minimize
import motif_core as mc

class OperatingReadout:
    def __init__(self,native,theta=None):
        self.native=native;self.theta=np.ones(2) if theta is None else np.asarray(theta,float).copy()
        self.upper=np.array([1.2,min(1.2,1/native.constants.isentropic_efficiency)])
    def __call__(self,case,q):
        d=self.native.diagnostics(q);g,h=self.theta
        flow=g*d['mLPin'];power=h*(g*d['power_static']+g**3*d['power_kinetic'])
        if not bool(torch.all((flow>0)&(power>0)).detach()):raise ValueError('nonpositive corrected turbine flow/power')
        return torch.cat((q,torch.stack((flow,power,d['TC']),dim=-1)),dim=-1)

class JointProblem(mc._Problem):
    def __init__(self,*args,alpha=.05,window=500.,stride=250.,**kw):
        super().__init__(*args,**kw);self.alpha=alpha;self.Ld0=None;self.im_scale=None
        self.W=[]
        for c in self.cases:
            t=c.time[c.fit_indices];rows=[]
            for start in np.arange(t[0],t[-1]-window+1e-6,stride):
                ix=np.flatnonzero((t>=start)&(t<=start+window))
                if len(ix)<3:continue
                w=np.zeros(len(t));dt=np.diff(t[ix]);w[ix[:-1]]+=dt/2;w[ix[1:]]+=dt/2
                rows.append(w/(t[ix[-1]]-t[ix[0]]))
            self.W.append(mc._tensor(np.asarray(rows),self.device))
        self.last_x=None
    def integral(self,preds):
        return torch.cat([w@((p[ix,7:9]-obs[:,7:9])/self.scale[7:9]) for p,ix,obs,w in zip(preds,self.fit_indices,self.observations,self.W)])
    def establish(self,x):
        xt=mc._tensor(x,self.device);rd,rr,g,p,_=self.residuals(xt)
        self.Ld0=max(float(rd.square().sum()),1e-12);self.jref=self.Ld0
        self.im_scale=torch.sqrt(self.integral(p).square().mean(0)).clamp(min=1e-6).detach()
    def value(self,x,gradient=True,return_predictions=True):
        xt=mc._tensor(x,self.device).requires_grad_(gradient)
        rd,rr,gauge,pred,q=self.residuals(xt)
        ld=rd.square().sum();ridge=rr.square().sum();g=gauge.square().sum()
        lm=(self.integral(pred)/self.im_scale).square().mean()
        cost=xt[self.offset:].sum()/(self.E*self.K)
        penalty=self.config.activation_weight*cost/self.cref
        reg=(ridge+g)/self.Ld0+penalty
        loss=(1-self.alpha)*ld/self.Ld0+self.alpha*lm+reg
        gr=torch.autograd.grad(loss,xt)[0].detach().cpu().numpy() if gradient else None
        met=dict(J=float(loss.detach()),Ld=float(ld.detach()),Ld_normalized=float(ld.detach())/self.Ld0,Lm=float(lm.detach()),Rtotal=float(reg.detach()),trajectory_ridge=float(ridge.detach()),shape_gauge=float(g.detach()),activation_penalty=float(penalty.detach()))
        if not np.isfinite(list(met.values())).all() or gradient and not np.isfinite(gr).all():raise ValueError('Nonfinite joint value')
        self.last_x=np.asarray(x).copy()
        return met,gr,[a.detach().cpu().numpy() for a in pred] if return_predictions else []
    def optimize_value(self,x,gradient=True):
        m,g,_=self.value(x,gradient,False);return m,g
    def refit(self,x):
        before=self.value(x,False,False)[0];theta0=self.readout.theta.copy()
        xt=mc._tensor(x,self.device)
        with torch.no_grad():
            _,_,qs,_=self.compose(xt)
            rows=[]
            for c,q,ix,obs,w in zip(self.cases,qs,self.fit_indices,self.observations,self.W):
                d=self.readout.native.diagnostics(q)
                rows.append((torch.stack((d['mLPin'][ix],d['power_static'][ix],d['power_kinetic'][ix]),dim=-1).detach(),obs[:,7:9],w))
        def f(theta):
            z=mc._tensor(theta,self.device).requires_grad_(True);a,b=z.unbind();ld=0.;ints=[]
            for d,obs,w in rows:
                predicted=torch.stack((a*d[:,0],b*(a*d[:,1]+a**3*d[:,2])),dim=-1)
                err=(predicted-obs)/self.scale[7:9]
                ld=ld+err.square().sum()/(len(rows)*len(d)*len(self.scale))
                ints.append(w@err)
            lm=(torch.cat(ints)/self.im_scale).square().mean()
            val=(1-self.alpha)*ld/self.Ld0+self.alpha*lm
            grad=torch.autograd.grad(val,z)[0]
            return float(val.detach()),grad.detach().cpu().numpy()
        sol=minimize(f,theta0,jac=True,method='L-BFGS-B',bounds=list(zip([.8,.8],self.readout.upper)),options={'maxiter':50,'ftol':1e-13,'gtol':1e-9})
        self.readout.theta=sol.x.copy()
        after=self.value(x,False,False)[0]
        accept=after['J']<=before['J']
        if not accept:self.readout.theta=theta0
        return dict(theta_before=theta0.tolist(),theta_proposed=sol.x.tolist(),theta_retained=self.readout.theta.tolist(),accepted=accept,J_before=before['J'],J_proposed=after['J'],iterations=int(sol.nit),solver_success=bool(sol.success),message=str(sol.message))
