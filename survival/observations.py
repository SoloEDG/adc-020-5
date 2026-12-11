from dataclasses import dataclass
import math

LOSS_TYPES = ('independent', 'worsening')

@dataclass(frozen=True)
class Observation:
    id: str
    entry: float
    exit: float
    cause: int
    weight: float = 1.0
    revision: int = 0
    lost: int = 0           # 1: the exit is a follow-up loss (never a target cause)
    loss_type: str = ''     # 'independent' (uninformative stop) | 'worsening' (informative)
    cutoff: int = 0          # 1: independent administrative cut-off of the study
    stratum: str = ''        # audit-design stratum label
    @staticmethod
    def parse(x, causes):
        if set(x) - {'id','entry','exit','cause','weight','revision','lost','loss_type','cutoff','stratum'}:
            raise ValueError('unsupported observation fields')
        o = Observation(**x)
        if not isinstance(o.id,str) or not o.id or type(o.cause) is not int or not 0 <= o.cause <= causes:
            raise ValueError('identity or cause')
        if type(o.revision) is not int or o.revision < 0:
            raise ValueError('revision')
        if type(o.lost) is not int or o.lost not in (0,1):
            raise ValueError('loss indicator')
        if type(o.cutoff) is not int or o.cutoff not in (0,1):
            raise ValueError('cutoff indicator')
        if not isinstance(o.loss_type,str) or not isinstance(o.stratum,str):
            raise ValueError('text fields')
        if o.lost:
            if o.cause: raise ValueError('loss is not a target cause')
            if o.cutoff: raise ValueError('loss and administrative cut-off are distinct')
            if o.loss_type not in LOSS_TYPES: raise ValueError('loss type')
        elif o.loss_type:
            raise ValueError('loss type without loss')
        if o.cutoff and (o.cause or o.lost):
            raise ValueError('cut-off is not a target cause or loss')
        if o.cutoff and o.loss_type:
            raise ValueError('loss type on cut-off')
        if any(type(v) not in (int,float) or not math.isfinite(v) for v in (o.entry,o.exit,o.weight)):
            raise ValueError('finite observation required')
        if not 0 <= o.entry < o.exit or o.weight <= 0:
            raise ValueError('observation bounds')
        return o
    @property
    def informative_loss(self):
        return bool(self.lost and self.loss_type=='worsening')
    @property
    def independent_loss(self):
        return bool(self.lost and self.loss_type=='independent')
    @property
    def administrative(self):
        return bool(self.cutoff)
    @property
    def observation_end(self):
        """True when the row ends observation without a target cause."""
        return self.cause==0

class Cohort:
    """Owns the currently published revision of each subject."""
    def __init__(self, causes):
        self.causes=causes; self._rows={}
    def publish(self, rows):
        proposed=dict(self._rows)
        for row in rows:
            o=Observation.parse(row,self.causes)
            old=proposed.get(o.id)
            if old and o.revision < old.revision: raise ValueError('stale revision')
            if old and o.revision == old.revision and old != o: raise ValueError('revision conflict')
            proposed[o.id]=o
        self._rows=proposed
    def snapshot(self):
        return tuple(self._rows[k] for k in sorted(self._rows))
