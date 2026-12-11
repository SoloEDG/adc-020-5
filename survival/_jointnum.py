"""Numerical helpers shared by the joint latent-class model."""
import math

def lse(values):
    """log(sum(exp(v))); tolerates -inf entries."""
    values = list(values)
    peak = max(values)
    if peak == -math.inf: return -math.inf
    if peak == math.inf: raise ValueError('non-representable log mass')
    return peak + math.log(math.fsum(math.exp(v - peak) for v in values))

def normalize(log_weights):
    """Return (weights summing to one, log normalizer)."""
    total = lse(log_weights)
    if not math.isfinite(total): raise ValueError('non-representable mixture weights')
    return tuple(math.exp(v - total) for v in log_weights), total

def softmax(logits):
    return normalize(logits)

def finite(values, name):
    for v in values:
        if not math.isfinite(v): raise ValueError('%s must be finite' % name)
    return values

def positive(name, values):
    for v in values:
        if not math.isfinite(v) or v <= 0: raise ValueError('%s must be positive and finite' % name)
    return values

