"""Driver joining tracking records, audit outcomes, joint training and risk.

Tracking and audit outcomes live in different processes; only the whitelisted
summaries returned by ``audit.tracking_summary`` / ``audit.audit_summary``
cross that boundary.  A joint run is computed at one explicit cutoff from
information legal at that cutoff: an audit outcome received or observed after
the cutoff is unusable, and the older censoring interpretation does not
survive alongside a matching audit outcome (``audit.reconcile`` replaces it).

For a stratum whose audit inclusion probability is zero (or with no usable
audited outcome at the cutoff), the overall population risk cannot be
validated from this audit design.  The driver returns the explicit
``cannot-validate-population-risk-from-audit-design`` status instead of a
number and never substitutes another stratum.
"""
from .audit import AuditDesign, AuditRecord, reconcile, verification
from .joint import class_posteriors, joint_update, population_risk, tracked_risk, JointState
from .observations import Observation

def joint_train(tracking_rows, audit_records, design, grid, strata, cutoff,
                state, causes, steps=1, lr=0.01, momentum=0.8, workers=1):
    """One-cutoff joint training with posteriors and population risk."""
    if not isinstance(design,AuditDesign): raise ValueError('audit design required')
    if not isinstance(state,JointState): raise ValueError('joint state required')
    if len(grid.ends)!=state.shape[0]: raise ValueError('model/grid shape')
    tracking=_tracking(tracking_rows,causes)
    audits=_audits(audit_records)
    rows,skipped=reconcile(tracking,audits,cutoff,grid.ends[-1])
    cur=state; reports=[]
    for _ in range(int(steps)):
        cur,rep=joint_update(cur,grid,rows,cutoff=cutoff,lr=lr,momentum=momentum,workers=workers)
        reports.append(rep)
    posts=class_posteriors(cur,grid,rows,cutoff=cutoff)
    applied=sum(1 for a in audits if a.usable)
    over=verification(design,audits,strata,cutoff)
    out=dict(cutoff=cutoff,steps=int(steps),subjects=len(rows),
             audit_selected=applied,audit_skipped=skipped,
             reports=reports,
             posteriors=tuple(dict(identity=p['identity'],revision=p['revision'],
                                   posterior=p['posterior'],endpoint=p['endpoint'])
                              for p in posts),
             verification=over,
             conditional_tracked_risk=tracked_risk(cur,grid,0.0,cutoff))
    if over['validated']:
        out['population_risk']=population_risk(cur,grid,0.0,cutoff)
    else:
        out['population_risk']=None
        out['population_risk_status']='cannot-validate-population-risk-from-audit-design'
        out['population_risk_message']=over['message']
    out['state']=cur
    return out

def _tracking(items,causes):
    rows=[]
    for x in items:
        rows.append(x if isinstance(x,Observation) else Observation.parse(dict(x),causes))
    return tuple(rows)

def _audits(items):
    return tuple(x if isinstance(x,AuditRecord) else AuditRecord.parse(dict(x)) for x in items)
