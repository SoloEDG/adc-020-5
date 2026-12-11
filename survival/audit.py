"""Audit of exits under a known sampling design.

Tracking records and audit outcomes are held by separate processes and only
the summaries needed for this joint update cross the process boundary.
Version matching is mandatory: an audit outcome is usable only together with
the tracking revision it was collected against.

An audited outcome *replaces* the censoring (or follow-up-loss) interpretation
of that subject's exit; the two are never counted together.  Audit outcomes
observed after a cutoff are not usable for a prediction at that older cutoff.
A population stratum whose audit inclusion probability is zero has no outcome
support, so the overall risk cannot be validated from this audit design and
no other stratum may be substituted for it.
"""
from dataclasses import dataclass
import math

from .observations import Observation

TRACKING_FIELDS = ('id','revision','entry','exit','cause','lost','loss_type','weight')
AUDIT_FIELDS = ('id','revision','exit','cause','selected','sampled','stratum','received_at')

@dataclass(frozen=True)
class AuditRecord:
    id: str
    revision: int
    exit: float
    cause: int
    selected: int
    sampled: float
    stratum: str
    received_at: float
    @staticmethod
    def parse(x):
        if set(x)-set(AUDIT_FIELDS): raise ValueError('unsupported audit fields')
        r=AuditRecord(**x)
        if not isinstance(r.id,str) or not r.id: raise ValueError('audit identity')
        if type(r.revision) is not int or r.revision<0: raise ValueError('audit revision')
        if type(r.selected) is not int or r.selected not in (0,1): raise ValueError('audit selection')
        if not isinstance(r.stratum,str): raise ValueError('audit stratum')
        for v in (r.exit,r.sampled,r.received_at):
            if type(v) not in (int,float) or not math.isfinite(v): raise ValueError('finite audit value')
        if r.exit<0 or not 0<=r.sampled<=1: raise ValueError('audit bounds')
        if r.selected and r.sampled<=0: raise ValueError('selected outcome needs positive inclusion probability')
        if r.cause>0 and not r.selected: raise ValueError('outcome only for selected subjects')
        if type(r.cause) is not int or r.cause<0: raise ValueError('audit cause')
        return r
    @property
    def usable(self):
        return self.selected==1

@dataclass(frozen=True)
class AuditDesign:
    """Known inclusion probability per audit stratum."""
    inclusion: tuple       # ((stratum, probability), ...)
    def probability(self, stratum):
        for name,p in self.inclusion:
            if name==stratum: return float(p)
        return 0.0
    def strata(self):
        return tuple(name for name,_ in self.inclusion)
    @staticmethod
    def build(mapping):
        if not isinstance(mapping,dict): raise ValueError('design mapping required')
        items=[]
        for name,p in mapping.items():
            if not isinstance(name,str) or not math.isfinite(float(p)) or not 0<=float(p)<=1:
                raise ValueError('audit inclusion probability')
            items.append((name,float(p)))
        return AuditDesign(tuple(sorted(items)))

def tracking_summary(rows):
    """Immutable summary the tracking process may expose."""
    out=[]
    for o in rows:
        if not isinstance(o,Observation): raise ValueError('observation required')
        out.append(dict(id=o.id,revision=o.revision,entry=o.entry,exit=o.exit,
                        cause=o.cause,lost=o.lost,loss_type=o.loss_type,weight=o.weight))
    return tuple(out)

def audit_summary(records):
    """Immutable summary the audit process may expose."""
    out=[]
    for r in records:
        out.append(dict(id=r.id,revision=r.revision,exit=r.exit,cause=r.cause,
                        selected=r.selected,sampled=r.sampled,stratum=r.stratum,
                        received_at=r.received_at))
    return tuple(out)

def _verify_fields(items, allowed, label):
    for item in items:
        if set(item)-set(allowed): raise ValueError('%s summary leaked fields' % label)
    return items

def reconcile(tracking_rows, audit_records, cutoff, grid_end=None):
    """Apply usability rules and replace censoring with audited outcomes.

    Returns ``(rows, status)``.  Each selected audit outcome replaces the
    subject's censoring (or follow-up-loss) interpretation; the two are never
    counted together.  An audit is usable only at a cutoff no earlier than its
    own observation and exit.  A tracking record that already carries a target
    cause must agree with the audited cause and exit, otherwise it is a
    conflict rather than a silent preference.
    """
    tracking={o.id:o for o in tracking_rows}
    if grid_end is not None:
        for o in tracking_rows:
            if o.exit>grid_end: raise ValueError('tracking beyond grid')
    reasons=[]
    replacements={}
    for r in audit_records:
        if not isinstance(r,AuditRecord): raise ValueError('audit record required')
        t=tracking.get(r.id)
        if t is None: raise ValueError('audit subject missing from tracking')
        if r.revision!=t.revision: raise ValueError('audit/tracking revision mismatch')
        if r.sampled<=0:
            reasons.append((r.id,'zero-inclusion-probability'))
            continue
        if not r.selected:
            reasons.append((r.id,'not-selected'))
            continue
        if r.received_at>cutoff:
            reasons.append((r.id,'received-after-cutoff'))
            continue
        if r.exit>cutoff:
            reasons.append((r.id,'observed-after-cutoff'))
            continue
        if r.exit<t.entry: raise ValueError('audit exit before entry')
        if grid_end is not None and r.exit>grid_end: raise ValueError('audit beyond grid')
        if r.cause>0 and r.exit<=t.entry: raise ValueError('audited event needs positive follow-up')
        if t.cause>0:
            if r.cause!=t.cause or abs(r.exit-t.exit)>0:
                raise ValueError('audit conflicts with known target event')
            continue
        if r.cause>0:
            replacements[t.id]=Observation(id=t.id,entry=t.entry,exit=r.exit,cause=r.cause,
                                            weight=t.weight,revision=t.revision)
        elif r.exit>t.entry:
            replacements[t.id]=Observation(id=t.id,entry=t.entry,exit=r.exit,cause=0,
                                            weight=t.weight,revision=t.revision,
                                            lost=t.lost,loss_type=t.loss_type,cutoff=t.cutoff)
    rows=tuple(sorted((replacements.get(o.id,o) for o in tracking_rows),key=lambda o:o.id))
    return rows,tuple(reasons)

def verification(design, audit_records, strata, cutoff):
    """Whether the audit design can support a population risk claim.

    A stratum with zero inclusion probability (or with no usable audited
    outcome at this cutoff) makes the overall risk unverifiable from this
    design.  Other strata are never borrowed to stand in for it.
    """
    if not isinstance(design,AuditDesign): raise ValueError('audit design required')
    wanted=tuple(strata)
    if not wanted: raise ValueError('target strata required')
    per_stratum=[]
    unverifiable=False
    for name in wanted:
        p=design.probability(name)
        usable=sum(1 for r in audit_records
                   if r.stratum==name and r.selected and r.received_at<=cutoff and r.exit<=cutoff)
        if p<=0:
            per_stratum.append(dict(stratum=name,status='unverifiable',reason='zero-inclusion-probability',usable=usable))
            unverifiable=True
        elif usable==0:
            per_stratum.append(dict(stratum=name,status='unverifiable',reason='no-usable-audit-outcome',usable=0))
            unverifiable=True
        else:
            per_stratum.append(dict(stratum=name,status='supported',reason='audit-outcomes',usable=usable,inclusion=p))
    if unverifiable:
        return dict(validated=False,status='cannot-validate-population-risk-from-audit-design',
                    strata=per_stratum,
                    message='inclusion-probability-zero or no outcome support: the overall risk cannot be validated from this audit design')
    return dict(validated=True,status='validated',strata=per_stratum)

def design_from_audits(default_inclusion, records):
    """Helper: infer a design only where inclusion probabilities are recorded.

    Strata never observed in the audit get zero inclusion, which triggers the
    unverifiable branch rather than an implicit substitution.
    """
    mapping={}
    for r in records:
        mapping.setdefault(r.stratum,r.sampled)
    return AuditDesign.build(mapping)
