import math

def exposure_report(grid, observations, causes):
    compiled=grid.compile(observations)
    exposures=[math.fsum(o.weight*dt[b] for o,dt,_ in compiled) for b in range(len(grid.ends))]
    events=[[math.fsum(o.weight for o,_,eb in compiled if eb==b and o.cause==c+1) for c in range(causes)] for b in range(len(grid.ends))]
    mle=[[n/e if e else None for n in ns] for e,ns in zip(exposures,events)]
    return dict(exposure=exposures,events=events,rate_mle=mle,subjects=len(compiled),
                censored=sum(o.cause==0 for o,_,_ in compiled),
                follow_up_loss=sum(o.cause==0 and getattr(o,'lost',0)==1 for o,_,_ in compiled),
                administrative=sum(o.cause==0 and getattr(o,'cutoff',0)==1 for o,_,_ in compiled))
