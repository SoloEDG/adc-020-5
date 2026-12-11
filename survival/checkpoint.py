import json, hashlib, os, tempfile
from .training import State
from .joint import JointState
from .timeline import Grid

def _canonical(payload):
    return json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def _envelope(payload):
    return dict(payload=payload,sha256=hashlib.sha256(_canonical(payload)).hexdigest())

def _write(path,envelope):
    folder=os.path.dirname(os.path.abspath(path))
    fd,tmp=tempfile.mkstemp(dir=folder,prefix='.checkpoint-')
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(envelope,f,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def save(path,state,grid):
    if isinstance(state,JointState):
        if state.shape[0]!=len(grid.ends): raise ValueError('model/grid shape')
        payload=dict(version=2,kind='joint',ends=grid.ends,
                     log_rates=state.log_rates,log_loss=state.log_loss,
                     log_prior=state.log_prior,velocity_rates=state.velocity_rates,
                     velocity_loss=state.velocity_loss,step=state.step)
        _write(path,_envelope(payload));return
    if len(state.log_rates)!=len(grid.ends): raise ValueError('model/grid shape')
    payload=dict(version=1,ends=grid.ends,log_rates=state.log_rates,velocity=state.velocity,step=state.step)
    _write(path,_envelope(payload))

def _read(path):
    with open(path) as f: envelope=json.load(f)
    p=envelope['payload']
    if hashlib.sha256(_canonical(p)).hexdigest()!=envelope['sha256']:
        raise ValueError('checkpoint integrity/version')
    return p

def load(path):
    p=_read(path)
    if p['version']==2:
        if p['kind']!='joint': raise ValueError('checkpoint kind/version')
        state=JointState(tuple(map(lambda s:tuple(map(tuple,s)),p['log_rates'])),
                         tuple(map(tuple,p['log_loss'])),tuple(p['log_prior']),
                         tuple(map(lambda s:tuple(map(tuple,s)),p['velocity_rates'])),
                         tuple(map(tuple,p['velocity_loss'])),p['step'])
        grid=Grid(tuple(p['ends']))
        if state.shape[0]!=len(grid.ends): raise ValueError('model/grid shape')
        return state,grid
    if p['version']!=1: raise ValueError('checkpoint integrity/version')
    state=State(tuple(map(tuple,p['log_rates'])),tuple(map(tuple,p['velocity'])),p['step'])
    grid=Grid(tuple(p['ends']))
    if len(state.log_rates)!=len(grid.ends): raise ValueError('model/grid shape')
    return state,grid
