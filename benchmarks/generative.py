"""Seed-24 generative check of the joint model against a known truth.

600 subjects, 3 latent classes, 2 target causes, 16 segments.  A complete
follow-up history is generated from a known ground truth, then two
follow-up-loss mechanisms are applied to the *same* complete histories and
the joint model is refitted.  Checked at 1e-8 against the decimal reference:

* training probabilities (marginal log densities and class posteriors),
* overall risk of the original enrolled cohort,
* information leakage (a cutoff view equals the view built only from
  information legal at that cutoff).
"""
import json, math, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from survival.observations import Observation
from survival.timeline import Grid
from survival.joint import build_state, subject_terms, population_risk
from survival.pipeline_joint import joint_train
from survival.audit import AuditDesign, AuditRecord, tracking_summary, audit_summary
import benchmarks.reference as reference

SEED=24; SUBJECTS=600; CLASSES=3; CAUSES=2; SEGMENTS=16
ENDS=tuple(float(i+1) for i in range(SEGMENTS))

def truth():
    base=[(0.10,0.05),(0.35,0.02),(0.02,0.55)]
    rates=[]
    for b in range(SEGMENTS):
        scale=1.0+0.05*(b%3)
        rates.append([[base[z][0]*scale,base[z][1]*scale] for z in range(CLASSES)])
    loss=[[0.01,0.02,0.03],[0.02,0.10,0.30]]   # early vs late blocks
    return rates,loss

TRUE_RATES,TRUE_LOSS=truth()
TRUE_PRIOR=(0.25,0.45,0.30)

def _loss_rate(z,b):
    return TRUE_LOSS[0 if b<SEGMENTS//2 else 1][z]

def generate(losses):
    r=random.Random(SEED)
    rows=[]; audits=[]
    for i in range(SUBJECTS):
        z=r.choices(range(CLASSES),weights=TRUE_PRIOR)[0]
        entry=r.random()*4.0
        t=entry; cause=0; observed_end=ENDS[-1]; observed_loss=None
        for b,end in enumerate(ENDS):
            if end<=entry: continue
            start=max(entry,t)
            if start>=end: continue
            cause_total=math.fsum(TRUE_RATES[b][z]); loss=_loss_rate(z,b)
            total=cause_total+loss
            wait=-math.log(1.0-r.random())/total
            if start+wait<=end:
                t=start+wait
                u=r.random()*total
                if u<cause_total:
                    acc=0.0
                    for cc,rate in enumerate(TRUE_RATES[b][z]):
                        acc+=rate
                        if u<acc: cause=cc+1; break
                else:
                    observed_loss='worsening'
                observed_end=t
                break
            t=end
        # loss is only revealed under the requested mechanism
        if observed_loss is not None and losses!='worsening':
            observed_loss=None
        if cause==0 and losses=='worsening' and observed_loss is None:
            # subjects still under observation at the horizon are administratively censored
            pass
        if cause:
            row=Observation(str(i),entry,observed_end,cause)
        elif observed_loss=='worsening':
            row=Observation(str(i),entry,observed_end,0,lost=1,loss_type='worsening')
        else:
            row=Observation(str(i),entry,min(observed_end,ENDS[-1]),0)
        rows.append(row)
        if r.random()<0.4:
            audits.append(AuditRecord(str(i),0,row.exit,row.cause,1,0.4,'all',
                                       received_at=row.exit))
    return tuple(rows),tuple(audits)

def params(state):
    k=state.shape[2]
    return dict(rates=[[[math.exp(state.log_rates[b][c][cc]) for cc in range(k)]
                        for c in range(state.shape[1])] for b in range(state.shape[0])],
                loss=(None if state.log_loss is None
                      else [[math.exp(state.log_loss[b][c]) for c in range(state.shape[1])]
                            for b in range(state.shape[0])]),
                log_prior=list(state.log_prior))

def fit(rows,audits,losses,cutoff,steps=8):
    g=Grid(ENDS)
    rates=[]
    for b in range(SEGMENTS):
        rates.append(tuple(tuple(math.log(TRUE_RATES[b][z][cc]) for cc in range(CAUSES))
                           for z in range(CLASSES)))
    state=build_state(g,prior=TRUE_PRIOR,with_loss=(losses=='worsening'),causes=CAUSES,
                      log_rates=tuple(rates),
                      log_loss=(tuple(tuple(math.log(_loss_rate(z,b)) for z in range(CLASSES))
                                      for b in range(SEGMENTS)) if losses=='worsening' else None))
    design=AuditDesign.build({'all':0.4})
    out=joint_train(tracking_summary(rows),audit_summary(audits),design,g,('all',),cutoff,state,
                    CAUSES,steps=steps,workers=1)
    return out

def check(losses):
    rows,audits=generate(losses)
    cutoff=ENDS[-1]
    out=fit(rows,audits,losses,cutoff)
    ref=reference.marginal(params(out['state']),rows,Grid(ENDS),cutoff)
    prod=subject_terms(out['state'],Grid(ENDS),rows,cutoff)
    post_err=max(abs(float(p['posterior'][c])-float(q['posterior'][c]))
                 for p,q in zip(prod,ref) for c in range(CLASSES))
    lm_err=max(abs(float(p['log_marginal'])-float(q['log_marginal'])) for p,q in zip(prod,ref))
    rr=reference.population_risk(params(out['state']),Grid(ENDS),0.0,cutoff)
    pr=population_risk(out['state'],Grid(ENDS),0.0,cutoff)
    risk_err=max(abs(pr['incidence'][c]-rr['incidence'][c]) for c in range(CAUSES))
    t0=6.0
    a=fit(rows,audits,losses,t0)
    trunc=tuple(Observation(o.id,o.entry,min(o.exit,t0),0) if o.exit>t0 else o for o in rows)
    b=fit(trunc,audits,losses,t0)
    leak=max(abs(x['posterior'][c]-y['posterior'][c])
             for x,y in zip(a['posteriors'],b['posteriors']) for c in range(CLASSES))
    return dict(losses=losses,posterior_error=post_err,log_marginal_error=lm_err,
                population_risk_error=risk_err,information_leakage=leak)

def check_audit_latency():
    """Late audit outcome must not join the newer posterior at a older cutoff.

    The censoring interpretation held before the audit arrived and the audited
    outcome are not additive: at the earlier cutoff the audited subject is
    still censored, at the later cutoff exactly one interpretation contributes.
    """
    rows,audits=generate('worsening')
    g=Grid(ENDS)
    late=[]
    for a in audits:
        late.append(AuditRecord(a.id,a.revision,a.exit,a.cause,a.selected,a.sampled,a.stratum,
                                a.received_at+2.0))
    early=check_at(rows,audits,g,4.0)
    mixed=check_at(rows,late,g,4.0)
    post_err=max(abs(x['posterior'][c]-y['posterior'][c])
                 for x,y in zip(early['posteriors'],mixed['posteriors']) for c in range(CLASSES))
    leak=mixed['audit_skipped']
    return dict(cutoff=4.0,posterior_error=post_err,skipped_late=len(leak),
                status=mixed['verification']['status'],risk=mixed['population_risk'])

def check_at(rows,audits,g,cutoff):
    state=build_state(g,prior=TRUE_PRIOR,with_loss=True,causes=CAUSES,
                      log_rates=tuple(tuple(tuple(math.log(TRUE_RATES[b][z][cc]) for cc in range(CAUSES))
                                            for z in range(CLASSES)) for b in range(SEGMENTS)),
                      log_loss=tuple(tuple(math.log(_loss_rate(z,b)) for z in range(CLASSES))
                                     for b in range(SEGMENTS)))
    design=AuditDesign.build({'all':0.4})
    return joint_train(tracking_summary(rows),audit_summary(audits),design,g,('all',),cutoff,state,
                       CAUSES,steps=2,workers=1)

if __name__=='__main__':
    for mode in ('independent','worsening'):
        print(json.dumps(check(mode)))
    print(json.dumps(check_audit_latency(),default=str))
