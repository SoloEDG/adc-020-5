"""High-accuracy reference for the joint latent-class model.

This is an independent, slower implementation used only as a correctness
oracle.  It evaluates the same marginal likelihood in ``decimal`` arithmetic
with far more precision than the production code, using direct
``exp``/``log`` of the exact continuous-time quantities rather than the
summation shortcuts in ``survival.joint``.

Everything here is pure and deterministic; it is not imported by the
production package at run time.
"""
import math
from decimal import Decimal, getcontext

getcontext().prec = 50

def _D(x): return Decimal(repr(x))

def _logf(params, o, exposure, event_bin, c):
    """High-precision class-z log density of one observation.

    ``params['rates']`` is [segment][class][cause]; ``params['loss']`` is
    [segment][class] or None.
    """
    rates=params['rates']
    loss=params['loss']
    area=Decimal(0)
    for b,dt in enumerate(exposure):
        area+=_D(dt)*sum(Decimal(repr(x)) for x in rates[b][c])
        if loss is not None:
            area+=_D(dt)*Decimal(repr(loss[b][c]))
    w=_D(o.weight)
    if o.cause:
        return w*(Decimal(repr(rates[event_bin][c][o.cause-1])).ln()-area)
    if o.lost and o.loss_type=='worsening':
        return w*(Decimal(repr(loss[event_bin][c])).ln()-area)
    return w*(-area)

def _lse(values):
    m=max(values)
    return m+(sum((v-m).exp() for v in values)).ln()

def marginal(params, observations, grid, cutoff):
    """Log marginal likelihood and posteriors, per observation."""
    z=len(params['rates'][0])
    out=[]
    for o in observations:
        if o.exit<=cutoff:
            row=o
        else:
            from dataclasses import replace
            row=replace(o,exit=cutoff,cause=0,lost=0,loss_type='',cutoff=0)
        exposure=grid.duration(row.entry,row.exit)
        event_bin=[i for i,e in enumerate(grid.ends) if row.exit<=e][0]
        logf=[_logf(params,row,exposure,event_bin,c) for c in range(z)]
        logits=[Decimal(repr(params['log_prior'][c]))+logf[c] for c in range(z)]
        m=_lse(logits)
        q=[(v-m).exp() for v in logits]
        out.append(dict(identity=o.id,posterior=q,log_marginal=m))
    return out

def population_risk(params, grid, start, stop):
    """High-precision per-class CIF then prior mixture."""
    classes=len(params['rates'][0])
    out=[Decimal(0) for _ in params['rates'][0][0]]
    survival=Decimal(0)
    for c in range(classes):
        rates=[[Decimal(repr(x)) for x in params['rates'][b][c]] for b in range(len(grid.ends))]
        left=_D(start)
        s=Decimal(1); cum=[Decimal(0) for _ in rates[0]]
        for b,end in enumerate(grid.ends):
            if end<=start: continue
            right=min(_D(end),_D(stop))
            dt=right-left
            if dt>0:
                row=rates[b]
                total=sum(row)
                event_mass=s*(1-(-total*dt).exp())
                for cc in range(len(row)): cum[cc]+=event_mass*(row[cc]/total)
                s*=(-total*dt).exp()
            left=_D(end)
        p=Decimal(repr(params['log_prior'][c])).exp()
        for cc in range(len(cum)): out[cc]+=p*cum[cc]
        survival+=p*s
    return dict(incidence=[float(v) for v in out],survival=float(survival))
