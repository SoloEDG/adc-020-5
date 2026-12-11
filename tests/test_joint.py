import unittest, math, random
from survival.observations import Observation
from survival.timeline import Grid
from survival.joint import (build_state, joint_update, subject_terms, class_posteriors,
                            population_risk, tracked_risk, posterior_means)
from survival.training import State, train_step
from survival.objective import evaluate

def _row(name,r):
    e=r.random()*2.0; x=e+0.1+r.random()*5
    return Observation(name,e,min(7.9,x),r.choice([0,0,0,1,2]))

class JointModel(unittest.TestCase):
    def setUp(self):
        self.g=Grid((1.,3.,8.))

    def test_loss_is_not_a_target_cause(self):
        base=dict(id='u',entry=0,exit=4,cause=0,lost=1,loss_type='worsening')
        with self.assertRaises(ValueError):
            Observation.parse(dict(base,cause=1),2)

    def test_independent_end_is_todays_censoring(self):
        rows=(Observation('x',.5,2,1),Observation('y',1,5,0,2),Observation('z',0,3,2))
        lost=tuple(Observation(o.id,o.entry,o.exit,0,o.weight,0,1,'independent') if o.cause==0 else o
                   for o in rows)
        s=build_state(self.g,prior=(1.0,),with_loss=True)
        a=-math.fsum(t['log_marginal'] for t in subject_terms(s,self.g,rows))
        b=-math.fsum(t['log_marginal'] for t in subject_terms(s,self.g,lost))
        self.assertLessEqual(abs(a-b),1e-12)

    def test_degenerate_matches_existing_training_exactly(self):
        r=random.Random(11)
        rows=tuple(_row(str(i),r) for i in range(40))
        old=State(tuple((math.log(.2),math.log(.3)) for _ in range(3)),tuple((0.,0.) for _ in range(3)))
        new=build_state(self.g,prior=(1.0,),with_loss=False,
                        log_rates=tuple(((math.log(.2),math.log(.3)),) for _ in range(3)))
        no,ro=train_step(old,self.g,rows)
        nn,rn=joint_update(new,self.g,rows)
        self.assertLessEqual(abs(ro['loss']-rn['loss']),1e-8)
        for b in range(3):
            for c in range(2):
                self.assertLessEqual(abs(no.log_rates[b][c]-nn.log_rates[b][0][c]),1e-8)

    def test_worsening_loss_changes_posterior(self):
        s=build_state(self.g,prior=(.2,.5,.3),log_rates=tuple(((math.log(.05),math.log(.4)),
                                                              (math.log(.7),math.log(.02)),
                                                              (math.log(.3),math.log(.1))) for _ in range(3)),
                      log_loss=tuple((math.log(.01),math.log(.5),math.log(.2)) for _ in range(3)))
        a=subject_terms(s,self.g,(Observation('u',0,4,0,lost=1,loss_type='independent'),))[0]
        b=subject_terms(s,self.g,(Observation('u',0,4,0,lost=1,loss_type='worsening'),))[0]
        self.assertGreater(max(abs(x-y) for x,y in zip(a['posterior'],b['posterior'])),1e-3)

    def test_population_risk_excludes_loss_and_is_not_tracked_risk(self):
        s=build_state(self.g,prior=(.25,.5,.25),causes=2,
                      log_rates=tuple(((math.log(.2),math.log(.1)),(math.log(.3),math.log(.15)),
                                       (math.log(.25),math.log(.05))) for _ in range(3)),
                      log_loss=tuple((math.log(.6),)*3 for _ in range(3)))
        pop=population_risk(s,self.g,0,8); track=tracked_risk(s,self.g,0,8)
        self.assertTrue(pop['population']); self.assertFalse(track['population'])
        self.assertGreater(sum(pop['incidence']),sum(track['incidence']))
        self.assertGreater(pop['incidence'][0],0)
        self.assertEqual(len(pop['incidence']),2)
        self.assertGreater(pop['incidence'][0],track['incidence'][0])

    def test_conditional_risk_flagged(self):
        s=build_state(self.g,prior=(.3,.3,.4))
        t=tracked_risk(s,self.g,0,8)
        self.assertIn('not the overall population risk',t['note'])
        self.assertEqual(t['conditional'],'still-under-observation')

    def test_cutoff_ignores_later_records(self):
        s=build_state(self.g,prior=(.2,.5,.3))
        full=(Observation('a',0,5,0,lost=1,loss_type='worsening'),
              Observation('b',0,7,1),Observation('c',0,2,2))
        trunc=(Observation('a',0,3,0),Observation('b',0,3,0),Observation('c',0,2,2))
        pa=class_posteriors(s,self.g,full,cutoff=3.0)
        pb=class_posteriors(s,self.g,trunc,cutoff=3.0)
        self.assertLessEqual(max(abs(x['posterior'][z]-y['posterior'][z])
                                 for x,y in zip(pa,pb) for z in range(3)),1e-12)
        a,_=joint_update(s,self.g,full,cutoff=3.0)
        b,_=joint_update(s,self.g,trunc,cutoff=3.0)
        self.assertEqual(a,b)

    def test_parallel_update_matches_serial(self):
        r=random.Random(24)
        rows=tuple(_row(str(i),r) for i in range(60))
        s=build_state(self.g,prior=(.2,.5,.3))
        a,ra=joint_update(s,self.g,rows,workers=1)
        b,rb=joint_update(s,self.g,rows,workers=3)
        for seg_a,seg_b in zip(a.log_rates,b.log_rates):
            for aa,bb in zip(seg_a,seg_b):
                for x,y in zip(aa,bb): self.assertLessEqual(abs(x-y),1e-13)
        for seg_a,seg_b in zip(a.velocity_rates,b.velocity_rates):
            for aa,bb in zip(seg_a,seg_b):
                for x,y in zip(aa,bb): self.assertLessEqual(abs(x-y),1e-13)
        self.assertLessEqual(abs(ra['loss']-rb['loss']),1e-13)
        self.assertEqual(a.log_prior,b.log_prior)

    def test_known_prior_not_updated(self):
        s=build_state(self.g,prior=(.2,.5,.3))
        n,_=joint_update(s,self.g,(Observation('x',0,2,1),))
        self.assertEqual(n.log_prior,s.log_prior)

    def test_administrative_cutoff_is_noninformative(self):
        s=build_state(self.g,prior=(.2,.5,.3),with_loss=True)
        a=subject_terms(s,self.g,(Observation('u',0,4,0),))[0]
        b=subject_terms(s,self.g,(Observation('u',0,4,0,cutoff=1),))[0]
        self.assertEqual(a['posterior'],b['posterior'])
        self.assertEqual(a['log_marginal'],b['log_marginal'])
        self.assertNotEqual(a['endpoint'],b['endpoint'])

    def test_independent_loss_equals_censoring_with_loss_mechanism(self):
        s=build_state(self.g,prior=(.2,.5,.3),with_loss=True)
        a=subject_terms(s,self.g,(Observation('u',0,4,0),))[0]
        b=subject_terms(s,self.g,(Observation('u',0,4,0,lost=1,loss_type='independent'),))[0]
        self.assertLessEqual(abs(a['log_marginal']-b['log_marginal']),1e-12)

    def test_posterior_means(self):
        s=build_state(self.g,prior=(.2,.5,.3))
        rows=(Observation('x',0,2,1),Observation('y',0,3,2))
        m=posterior_means(s,self.g,rows)
        self.assertLessEqual(abs(sum(m['mean_posterior'])-1),1e-12)

if __name__=='__main__':
    unittest.main()
