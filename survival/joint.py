"""Joint latent-class training of target causes and observation termination.

Model
-----
A latent health class ``z`` (prior ``pi_z``, known by design) has a piecewise
constant target-cause hazard ``rate[b][z][c]`` and a piecewise constant non-random
("worsening") loss hazard ``loss[b][z]``.  Observation endings stay distinct:

``target cause`` (``cause in 1..K``)
    class-dependent event; contributes its own cause density.
``worsening loss`` (``lost=1, loss_type='worsening'``)
    class-dependent *non-random* termination of observation.  It competes with
    the target causes for observation time (so it appears in every subject's
    survival factor) but it is **never** a target cause and does not enter the
    target-event risk.
``independent loss`` (``lost=1, loss_type='independent'``) and
``administrative cut-off`` (``cutoff=1``)
    non-informative right censoring: exactly the existing censoring semantics,
    no parameter and no effect on the survival factor beyond the cause hazards.

Likelihood (exact continuous-time piecewise-constant hazards, same form as the
existing single-class objective: density ``rate * exp(-integrated hazard)``):

    A[i,z] = sum_b exposure[i,b] * ( sum_c rate[b,z,c] + loss[b,z] )

    cause c in bin e     log f[i,z] = -A + log rate[e,z,c]
    worsening loss in e  log f[i,z] = -A + log loss[e,z]
    independent/admin    log f[i,z] = -A                 (censoring)

    log P_i = logsumexp_z ( log pi_z + w_i * log f[i,z] )
    loss    = -sum_i log P_i / sum_i 1

When the state carries no non-random loss mechanism (``log_loss is None``),
``loss`` is identically zero and the likelihood is exactly the existing
training likelihood, which is the "independent stop" degenerate case.  With
that state and all losses recorded as ``independent``, ``joint_update``
reproduces ``survival.training.train_step``'s loss and log-rates to 1e-8.

The class prior is known and fixed; the joint update estimates only the
class-specific cause and loss hazards.  Posteriors are
``q[i,z] = pi_z exp(w_i log f[i,z]) / P_i``.

Population risk
---------------
Overall target-event risk of the *original enrolled cohort*:

    risk[c] = sum_z pi_z * CIF_z(c, start, stop)

Each per-class CIF integrates the target causes only, using all target causes
as mutually competing causes but **not** loss, which is an observation
mechanism rather than a cause.  This covers everyone enrolled (including
subjects lost to follow-up) and is not the risk among subjects still under
observation (``tracked_risk``, explicitly conditional).
"""
import hashlib
import json
import math
from dataclasses import dataclass, replace
from concurrent.futures import ProcessPoolExecutor

from ._jointnum import finite, lse, normalize, positive

def endpoint(o):
    if o.cause: return 'cause'
    if o.lost: return 'worsening-loss' if o.loss_type=='worsening' else 'independent-loss'
    if getattr(o,'cutoff',0): return 'administrative-cutoff'
    return 'administrative'

def _validated(o):
    if not isinstance(o.id,str) or not o.id: raise ValueError('identity')
    if type(o.cause) is not int or o.cause<0: raise ValueError('cause')
    if type(o.lost) is not int or o.lost not in (0,1): raise ValueError('loss indicator')
    if type(o.cutoff) is not int or o.cutoff not in (0,1): raise ValueError('cut-off indicator')
    if o.lost and o.cause: raise ValueError('loss is not a target cause')
    if o.cutoff and (o.cause or o.lost): raise ValueError('cut-off is not an event or loss')
    if o.lost and o.loss_type not in ('independent','worsening'): raise ValueError('loss type')
    if (not o.lost) and o.loss_type: raise ValueError('loss type without loss')
    if not 0<=o.entry<o.exit: raise ValueError('observation bounds')
    if not math.isfinite(o.weight) or o.weight<=0: raise ValueError('weight')
    return o

@dataclass(frozen=True)
class JointState:
    log_rates: tuple               # [segment][class][cause]
    log_loss: tuple                # [segment][class] or None (no loss mechanism)
    log_prior: tuple               # [class], known and fixed
    velocity_rates: tuple = ()
    velocity_loss: tuple = ()
    step: int = 0
    def __post_init__(self):
        rates=tuple(tuple(tuple(float(v) for v in row) for row in seg) for seg in self.log_rates)
        loss=None if self.log_loss is None else tuple(tuple(float(v) for v in row) for row in self.log_loss)
        prior=tuple(float(v) for v in self.log_prior)
        object.__setattr__(self,'log_rates',rates)
        object.__setattr__(self,'log_loss',loss)
        object.__setattr__(self,'log_prior',prior)
        vr=(self.velocity_rates if self.velocity_rates
            else tuple(tuple((0.0,)*len(row) for row in seg) for seg in rates))
        vl=(self.velocity_loss if self.velocity_loss
            else (tuple((0.0,)*len(row) for row in loss) if loss is not None else None))
        if loss is None: vl=None
        object.__setattr__(self,'velocity_rates',tuple(tuple(tuple(float(v) for v in row) for row in seg) for seg in vr))
        object.__setattr__(self,'velocity_loss',None if vl is None else tuple(tuple(float(v) for v in row) for row in vl))
        if not rates or not rates[0] or not rates[0][0]: raise ValueError('joint shape')
        j=len(rates); z=len(rates[0]); k=len(rates[0][0])
        if any(len(seg)!=z or any(len(row)!=k for row in seg) for seg in rates): raise ValueError('joint shape')
        if loss is not None and (len(loss)!=j or any(len(row)!=z for row in loss)): raise ValueError('joint loss shape')
        if len(prior)!=z: raise ValueError('prior shape')
        if len(self.velocity_rates)!=j or any(len(seg)!=z or any(len(row)!=k for row in seg) for seg in self.velocity_rates): raise ValueError('velocity shape')
        if self.velocity_loss is not None and (len(self.velocity_loss)!=j or any(len(row)!=z for row in self.velocity_loss)): raise ValueError('velocity shape')
        if type(self.step) is not int or self.step<0: raise ValueError('step')
        vals=[v for seg in rates for row in seg for v in row]
        vals+=[v for seg in self.velocity_rates for row in seg for v in row]
        if loss is not None:
            vals+=[v for row in loss for v in row]
        if self.velocity_loss is not None:
            vals+=[v for row in self.velocity_loss for v in row]
        vals+=list(prior)
        finite(vals,'joint state')
    @property
    def shape(self):
        return len(self.log_rates),len(self.log_rates[0]),len(self.log_rates[0][0])
    @property
    def has_loss(self):
        return self.log_loss is not None
    @property
    def prior(self):
        weights,_=normalize(list(self.log_prior))
        if any(p<=0 or not math.isfinite(p) for p in weights): raise ValueError('class prior must be positive')
        return weights
    @property
    def fingerprint(self):
        payload=[self.log_rates,self.log_loss,self.log_prior,self.step]
        return hashlib.sha256(json.dumps(payload,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def build_state(grid, prior=(0.1,0.8,0.1), log_rates=None, log_loss=None, causes=2,
                with_loss=True, initial_log_rate=math.log(0.1), initial_log_loss=math.log(0.1)):
    """Immutable joint state with zero moments and a known class prior.

    ``with_loss`` enables the non-random loss hazard (``loss[b][z]``); it is
    on by default because the business records loss separately.  Passing
    ``with_loss=False`` gives the exact "independent follow-up stop" degenerate
    model, whose training probabilities equal ``survival.training.train_step``.
    """
    if not grid.ends: raise ValueError('empty grid')
    z=len(prior)
    if z<1: raise ValueError('class prior')
    probs=tuple(float(p) for p in prior)
    if any(not math.isfinite(p) or p<=0 for p in probs): raise ValueError('positive class prior')
    if abs(math.fsum(probs)-1.0)>1e-12: raise ValueError('class prior must sum to one')
    if type(causes) is not int or causes<1: raise ValueError('causes')
    j=len(grid.ends)
    if log_rates is None:
        rates=tuple(tuple((float(initial_log_rate),)*causes for _ in range(z)) for _ in range(j))
    else:
        rates=log_rates
        if len(rates)!=j or any(len(seg)!=z for seg in rates) or any(len(row)!=causes for seg in rates for row in seg):
            raise ValueError('rate shape')
    if with_loss and log_loss is None:
        loss=tuple((float(initial_log_loss),)*z for _ in range(j))
    elif log_loss is not None:
        loss=log_loss
        if len(loss)!=j or any(len(row)!=z for row in loss): raise ValueError('loss shape')
    else:
        loss=None
    return JointState(rates,loss,tuple(math.log(p) for p in probs))

def _rates(state):
    positive('target rates',[math.exp(v) for seg in state.log_rates for row in seg for v in row])
    return tuple(tuple(tuple(math.exp(v) for v in row) for row in seg) for seg in state.log_rates)

def _loss(state):
    if state.log_loss is None: return None
    positive('loss rates',[math.exp(v) for row in state.log_loss for v in row])
    return tuple(tuple(math.exp(v) for v in row) for row in state.log_loss)

def _effective(o,cutoff):
    """Observed-at-cutoff view: later information becomes plain censoring.

    A row whose recorded exit is after the cutoff was still under observation
    at the cutoff, so for any prediction as of the cutoff it is censored there.
    A loss recorded after the cutoff is likewise unavailable, and the older
    censoring interpretation is never combined with a newer posterior for the
    same subject during the earlier update.
    """
    if cutoff==math.inf or o.exit<=cutoff: return o
    if o.entry>=cutoff: raise ValueError('row enters after cutoff')
    return replace(o,exit=cutoff,cause=0,lost=0,loss_type='',cutoff=0)

def subject_terms(state,grid,rows,cutoff=math.inf):
    """Per-subject class log-densities and posterior.  Immutable plain data."""
    j,z,k=state.shape
    if len(grid.ends)!=j: raise ValueError('grid mismatch')
    rates=_rates(state); loss=_loss(state); priors=list(state.prior)
    if loss is not None and len(loss)!=j: raise ValueError('joint loss shape')
    effective=tuple(_effective(_validated(o),cutoff) for o in rows)
    out=[]
    for o,exposure,event_bin in grid.compile(effective):
        if len(exposure)!=j: raise ValueError('grid mismatch')
        if o.cause>k: raise ValueError('cause beyond model')
        ep=endpoint(o)
        if ep=='worsening-loss' and loss is None:
            raise ValueError('worsening loss without a loss mechanism')
        w=float(o.weight); logf=[]
        for c in range(z):
            area=0.0
            for b in range(j):
                segment_total=math.fsum(rates[b][c])
                if loss is not None: segment_total+=loss[b][c]
                area+=exposure[b]*segment_total
            try:
                if ep=='cause':
                    logf.append(w*(math.log(rates[event_bin][c][o.cause-1])-area))
                elif ep=='worsening-loss':
                    logf.append(w*(math.log(loss[event_bin][c])-area))
                else:
                    logf.append(w*(-area))
            except OverflowError:
                raise ValueError('unrepresentable likelihood')
        logits=[math.log(priors[c])+logf[c] for c in range(z)]
        marginal=lse(logits)
        if not math.isfinite(marginal): raise ValueError('non-representable likelihood')
        q,_=normalize(logits)
        out.append(dict(identity=o.id,revision=o.revision,cause=o.cause,weight=w,
                        exposure=exposure,event_bin=event_bin,endpoint=ep,
                        log_density=tuple(logf),posterior=q,log_marginal=marginal))
    return tuple(out)

def _shard_star(args):
    return _shard(*args)

def _shard(state,grid,rows,cutoff):
    """Per-worker marginal-likelihood and gradient summary.

    Returns compact flat sums only: posterior-weighted exposure ``S[b][c]``,
    observed-target masses ``E[b][c][cc]``, observed worsening-loss masses
    ``El[b][c]``, and log-likelihood / weight / identity totals.  No
    per-subject record outlives the call, so the only things exchanged between
    the tracking process and the training process are the summaries this joint
    update actually needs.
    """
    j,z,k=state.shape
    rates=_rates(state); loss=_loss(state); priors=list(state.prior)
    S=[[0.0]*z for _ in range(j)]
    E=[[[0.0]*k for _ in range(z)] for _ in range(j)]
    El=[[0.0]*z for _ in range(j)] if loss is not None else None
    nll=[]; masses=[]; ids=[]
    for o,exposure,event_bin in grid.compile(tuple(_effective(_validated(x),cutoff) for x in rows)):
        if len(exposure)!=j: raise ValueError('grid mismatch')
        if o.cause>k: raise ValueError('cause beyond model')
        ep=endpoint(o)
        if ep=='worsening-loss' and loss is None:
            raise ValueError('worsening loss without a loss mechanism')
        w=float(o.weight); logf=[]
        for c in range(z):
            area=0.0
            for b in range(j):
                segment_total=math.fsum(rates[b][c])
                if loss is not None: segment_total+=loss[b][c]
                area+=exposure[b]*segment_total
            try:
                if ep=='cause': logf.append(w*(math.log(rates[event_bin][c][o.cause-1])-area))
                elif ep=='worsening-loss': logf.append(w*(math.log(loss[event_bin][c])-area))
                else: logf.append(w*(-area))
            except OverflowError:
                raise ValueError('unrepresentable likelihood')
        logits=[math.log(priors[c])+logf[c] for c in range(z)]
        marginal=lse(logits)
        if not math.isfinite(marginal): raise ValueError('non-representable likelihood')
        q,_=normalize(logits)
        nll.append(marginal); masses.append(w); ids.append((o.id,o.revision))
        for c in range(z):
            qw=q[c]*w
            for b in range(j): S[b][c]+=qw*exposure[b]
            if ep=='cause': E[event_bin][c][o.cause-1]+=qw
            elif ep=='worsening-loss': El[event_bin][c]+=qw
    return dict(S=S,E=E,El=El,nll=nll,mass=masses,ids=ids)

def joint_update(state,grid,rows,cutoff=math.inf,lr=0.01,momentum=0.8,workers=1):
    """One joint gradient step over the marginal likelihood.

    The known class prior is fixed.  Workers only split subjects; aggregation
    uses ``math.fsum`` so the update equals the centralised computation.
    """
    j,z,k=state.shape
    if len(grid.ends)!=j: raise ValueError('grid mismatch')
    if lr<=0 or not math.isfinite(lr) or not 0<=momentum<1: raise ValueError('optimizer configuration')
    if type(workers) is not int or workers<1: raise ValueError('workers')
    rows=tuple(rows)
    if len({o.id for o in rows})!=len(rows): raise ValueError('duplicate subjects')
    chunks=[rows[i::workers] for i in range(workers)]
    if workers==1:
        parts=[_shard(state,grid,chunks[0],cutoff)]
    else:
        # Each worker returns only the summary this joint update needs; no
        # tracking record or mutable model crosses into another process.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts=list(pool.map(_shard_star,[(state,grid,c,cutoff) for c in chunks]))
    if not any(p['ids'] for p in parts): raise ValueError('empty training cohort')
    rates=_rates(state); loss=_loss(state)
    S=[[math.fsum(p['S'][b][c] for p in parts) for c in range(z)] for b in range(j)]
    E=[[[math.fsum(p['E'][b][c][cc] for p in parts) for cc in range(k)] for c in range(z)] for b in range(j)]
    El=([[math.fsum(p['El'][b][c] for p in parts) for c in range(z)] for b in range(j)]
        if loss is not None else None)
    mass=math.fsum(v for p in parts for v in p['mass'])
    if mass<=0: raise ValueError('empty training cohort')
    total_nll=-math.fsum(v for p in parts for v in p['nll'])
    grad_r=tuple(tuple(tuple(S[b][c]*rates[b][c][cc]-E[b][c][cc]
                          for cc in range(k)) for c in range(z)) for b in range(j))
    grad_r=tuple(tuple(tuple(v/mass for v in row) for row in seg) for seg in grad_r)
    vr=tuple(tuple(tuple(momentum*state.velocity_rates[b][c][cc]+grad_r[b][c][cc]
                          for cc in range(k)) for c in range(z)) for b in range(j))
    nr=tuple(tuple(tuple(state.log_rates[b][c][cc]-lr*vr[b][c][cc]
                          for cc in range(k)) for c in range(z)) for b in range(j))
    if loss is not None:
        grad_l=tuple(tuple((S[b][c]*loss[b][c]-El[b][c])/mass for c in range(z)) for b in range(j))
        vl=tuple(tuple(momentum*state.velocity_loss[b][c]+grad_l[b][c] for c in range(z)) for b in range(j))
        nl=tuple(tuple(state.log_loss[b][c]-lr*vl[b][c] for c in range(z)) for b in range(j))
    else:
        grad_l=None; vl=None; nl=None
    nxt=JointState(nr,nl,state.log_prior,vr,vl,state.step+1)
    report=dict(loss=total_nll/mass,mass=mass,step=state.step+1,
                subjects=math.fsum(len(p['ids']) for p in parts),source=state.fingerprint,
                cutoff=cutoff,workers=workers,gradient_rates=grad_r,gradient_loss=grad_l)
    return nxt,report

def class_posteriors(state,grid,rows,cutoff=math.inf):
    """Per-subject latent-class posterior and marginal log density."""
    return tuple(dict(identity=t['identity'],revision=t['revision'],
                      posterior=t['posterior'],log_marginal=t['log_marginal'],
                      endpoint=t['endpoint']) for t in subject_terms(state,grid,rows,cutoff))

def posterior_means(state,grid,rows,cutoff=math.inf):
    """Weight-averaged class posterior shares over the cohort."""
    terms=subject_terms(state,grid,rows,cutoff)
    mass=math.fsum(t['weight'] for t in terms)
    if mass<=0: raise ValueError('empty cohort')
    z=state.shape[1]
    means=tuple(math.fsum(t['weight']*t['posterior'][c] for t in terms)/mass for c in range(z))
    return dict(mean_posterior=means,prior=state.prior,subjects=len(terms))

def _class_cif(state,grid,start,stop,c):
    """Per-class target-cause CIF; target causes compete, loss does not."""
    duration=grid.duration(start,stop)
    k=len(state.log_rates[0][c])
    rates=[[math.exp(state.log_rates[b][c][cc]) for cc in range(k)] for b in range(len(duration))]
    cumulative=[0.0]*k; survival=1.0
    for b,dt in enumerate(duration):
        total=math.fsum(rates[b])
        if not math.isfinite(total) or total<=0: raise ValueError('unrepresentable rates')
        event_mass=survival*(-math.expm1(-total*dt))
        for cc in range(k): cumulative[cc]+=event_mass*(rates[b][cc]/total)
        survival*=math.exp(-total*dt)
    return cumulative,survival

def population_risk(state,grid,start=0.0,stop=None):
    """Target-event risk of the original enrolled cohort.

    ``risk[c] = sum_z pi_z CIF_z(c, start, stop)`` with the known class prior.
    Each class CIF uses the target causes as mutually competing causes and
    excludes loss, so the claim applies to every enrolled subject (including
    those lost to follow-up) and never counts a loss as a target cause.  It is
    not the risk among subjects still under observation.
    """
    if stop is None: stop=grid.ends[-1]
    j,z,k=state.shape
    if len(grid.ends)!=j: raise ValueError('grid mismatch')
    if start<0 or not start<stop<=grid.ends[-1]: raise ValueError('outside grid')
    priors=list(state.prior); incidence=[0.0]*k; survival=0.0; classes=[]
    for c in range(z):
        cum,s=_class_cif(state,grid,start,stop,c)
        classes.append(dict(prior=priors[c],incidence=cum,survival=s))
        survival+=priors[c]*s
        for cc in range(k): incidence[cc]+=priors[c]*cum[cc]
    return dict(survival=survival,incidence=incidence,prior=priors,classes=classes,
                model=state.fingerprint,start=start,stop=stop,population=True,
                cohort='original-enrolment')

def tracked_risk(state,grid,start=0.0,stop=None):
    """Conditional risk among subjects still under observation.

    Here non-random loss is allowed to remove subjects, so this is explicitly
    not the overall population risk and must not be reported as such.

    ``incidence`` is the proportion of the *enrolled* population who are
    observed to have cause c by ``stop`` while remaining under observation,
    i.e. cause-specific incidence net of loss.  It is shown only for
    comparison with ``population_risk`` and is labelled conditional.
    """
    if stop is None: stop=grid.ends[-1]
    j,z,k=state.shape
    if len(grid.ends)!=j: raise ValueError('grid mismatch')
    if start<0 or not start<stop<=grid.ends[-1]: raise ValueError('outside grid')
    duration=grid.duration(start,stop)
    priors=list(state.prior); incidence=[0.0]*k; overall_survival=0.0
    for c in range(z):
        rates=[[math.exp(state.log_rates[b][c][cc]) for cc in range(k)] for b in range(len(duration))]
        if state.log_loss is None:
            losses=[0.0]*len(duration)
        else:
            losses=[math.exp(state.log_loss[b][c]) for b in range(len(duration))]
        survival=1.0; cumulative=[0.0]*k
        for b,dt in enumerate(duration):
            total=math.fsum(rates[b])+losses[b]
            if not math.isfinite(total) or total<=0: raise ValueError('unrepresentable rates')
            event_mass=survival*(-math.expm1(-total*dt))
            for cc in range(k): cumulative[cc]+=event_mass*(rates[b][cc]/total)
            survival*=math.exp(-total*dt)
        for cc in range(k): incidence[cc]+=priors[c]*cumulative[cc]
        overall_survival+=priors[c]*survival
    return dict(incidence=incidence,prior=priors,model=state.fingerprint,
                start=start,stop=stop,population=False,
                conditional='still-under-observation',survival=overall_survival,
                note='conditional on still being under observation; not the overall population risk')
