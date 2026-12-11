import argparse,json,math
from .observations import Cohort
from .stream import RecordStream
from .timeline import Grid
from .training import State,train_step
from .prediction import predict
from .diagnostics import exposure_report
from .checkpoint import save,load
from .joint import build_state,joint_update,class_posteriors,population_risk,posterior_means
from .audit import AuditDesign,AuditRecord,tracking_summary,audit_summary
from .pipeline_joint import joint_train

def load_rows(path,causes):
    cohort=Cohort(causes);stream=RecordStream(cohort)
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8192),b''):stream.feed(block)
    stream.finish();return tuple(cohort.snapshot())

def load_jsonl(path):
    items=[]
    with open(path) as f:
        for line in f:
            line=line.strip()
            if line: items.append(json.loads(line))
    return tuple(items)

def legacy(args):
    rows=load_rows(args.input,args.causes)
    grid=Grid(tuple(map(float,args.ends.split(','))))
    state=State(tuple((math.log(0.1),)*args.causes for _ in grid.ends),tuple((0.0,)*args.causes for _ in grid.ends))
    history=[]
    for _ in range(args.steps):state,r=train_step(state,grid,rows,args.workers);history.append(r)
    if args.checkpoint:
        save(args.checkpoint,state,grid);restored,g=load(args.checkpoint)
        if restored!=state or g!=grid:raise RuntimeError('checkpoint mismatch')
    print(json.dumps(dict(history=history,prediction=predict(state,grid,0,grid.ends[-1]),diagnostics=exposure_report(grid,rows,args.causes)),allow_nan=False))

def joint(args):
    rows=load_rows(args.input,args.causes)
    grid=Grid(tuple(map(float,args.ends.split(','))))
    prior=tuple(map(float,args.prior.split(',')))
    state=build_state(grid,prior=prior,causes=args.causes,with_loss=not args.no_loss)
    cutoff=float(args.cutoff) if args.cutoff else grid.ends[-1]
    strata=tuple(s for s in args.strata.split(',') if s)
    design=AuditDesign.build(_design(args.design))
    audits=tuple(AuditRecord.parse(x) for x in load_jsonl(args.audit)) if args.audit else ()
    out=joint_train(tracking_summary(rows),audit_summary(audits),design,grid,strata,cutoff,state,
                    args.causes,steps=args.steps,workers=args.workers)
    if args.checkpoint:
        save(args.checkpoint,out['state'],grid);restored,g=load(args.checkpoint)
        if restored!=out['state'] or g!=grid:raise RuntimeError('checkpoint mismatch')
    payload=dict(cutoff=cutoff,posterior_means=posterior_means(out['state'],grid,
                  tuple(o for o in rows if o.exit<=cutoff)),
                 population_risk=out['population_risk'],
                 population_risk_status=out.get('population_risk_status'),
                 verification=out['verification'],
                 posteriors=out['posteriors'],
                 history=out['reports'])
    print(json.dumps(payload,allow_nan=False))

def _design(text):
    mapping={}
    for item in text.split(','):
        item=item.strip()
        if not item: continue
        name,value=item.split('=')
        mapping[name]=float(value)
    return mapping

def main():
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('--ends',default='1,2,4,8')
    p.add_argument('--causes',type=int,default=2)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--steps',type=int,default=3)
    p.add_argument('--checkpoint')
    p.add_argument('--joint',action='store_true')
    p.add_argument('--prior',default='0.25,0.45,0.30')
    p.add_argument('--cutoff')
    p.add_argument('--audit')
    p.add_argument('--strata',default='all')
    p.add_argument('--design',default='all=1.0')
    p.add_argument('--no-loss',action='store_true')
    a=p.parse_args()
    (joint if a.joint else legacy)(a)
if __name__=='__main__':main()
