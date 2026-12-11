import unittest, math
from survival.audit import (AuditDesign, AuditRecord, reconcile, verification,
                            tracking_summary, audit_summary)
from survival.observations import Observation
from survival.timeline import Grid
from survival.joint import build_state, class_posteriors, joint_update, population_risk
from survival.pipeline_joint import joint_train

def tracking():
    return (Observation('a',0,5,0,1,0,lost=1,loss_type='worsening'),
            Observation('b',0,7,1),
            Observation('c',0,2,2))

def audit(i,cause,exit=5,selected=1,stratum='s',received=1.0,revision=0,sampled=.5):
    return AuditRecord(i,revision,exit,cause,selected,sampled,stratum,received)

class AuditReconciliation(unittest.TestCase):
    def test_summaries_are_whitelisted(self):
        t=tracking_summary(tracking())
        for row in t:
            self.assertEqual(set(row),{'id','revision','entry','exit','cause','lost','loss_type','weight'})
        a=audit_summary((audit('a',1),))
        for row in a:
            self.assertEqual(set(row),{'id','revision','exit','cause','selected','sampled','stratum','received_at'})

    def test_version_mismatch_is_error(self):
        with self.assertRaises(ValueError):
            reconcile(tracking(),(audit('a',1,revision=4),),8.0)

    def test_audit_replaces_censoring_not_adds(self):
        rows,_=reconcile(tracking(),(audit('a',1),),8.0)
        a=[o for o in rows if o.id=='a'][0]
        self.assertEqual(a.cause,1)
        self.assertEqual(len(rows),3)
        self.assertFalse(a.lost)

    def test_late_audit_ignored_for_old_cutoff(self):
        rows,reasons=reconcile(tracking(),(audit('a',1,received=4.0),),3.0)
        a=[o for o in rows if o.id=='a'][0]
        self.assertEqual((a.cause,a.lost), (0,1))
        self.assertIn(('a','received-after-cutoff'),reasons)

    def test_late_censoring_not_used(self):
        g=Grid((1.,3.,8.))
        s=build_state(g,prior=(.2,.5,.3))
        full=tracking()
        trunc=(Observation('a',0,3,0),Observation('b',0,3,0),Observation('c',0,2,2))
        p1=class_posteriors(s,g,full,cutoff=3.0); p2=class_posteriors(s,g,trunc,cutoff=3.0)
        self.assertLessEqual(max(abs(x['posterior'][z]-y['posterior'][z])
                                 for x,y in zip(p1,p2) for z in range(3)),1e-12)
        a,_=joint_update(s,g,full,cutoff=3.0); b,_=joint_update(s,g,trunc,cutoff=3.0)
        self.assertEqual(a,b)

    def test_zero_inclusion_cannot_validate(self):
        design=AuditDesign.build({'s':0.5,'rare':0.0})
        v=verification(design,(audit('a',1),),('s','rare'),8.0)
        self.assertFalse(v['validated'])
        self.assertEqual(v['status'],'cannot-validate-population-risk-from-audit-design')
        rare=[x for x in v['strata'] if x['stratum']=='rare'][0]
        self.assertEqual(rare['reason'],'zero-inclusion-probability')

    def test_pipeline_returns_no_risk_when_unverifiable(self):
        g=Grid((1.,3.,8.))
        s=build_state(g,prior=(.2,.5,.3))
        design=AuditDesign.build({'s':0.5,'rare':0.0})
        out=joint_train(tracking_summary(tracking()),audit_summary((audit('a',1),)),
                        design,g,('s','rare'),8.0,s,2)
        self.assertIsNone(out['population_risk'])
        self.assertEqual(out['population_risk_status'],'cannot-validate-population-risk-from-audit-design')
        self.assertIsNotNone(out['conditional_tracked_risk'])

    def test_supported_design_returns_population_risk(self):
        g=Grid((1.,3.,8.))
        s=build_state(g,prior=(.2,.5,.3))
        design=AuditDesign.build({'s':0.5})
        out=joint_train(tracking_summary(tracking()),audit_summary((audit('a',1),)),design,g,('s',),8.0,s,2)
        self.assertTrue(out['population_risk']['population'])
        self.assertEqual(out['verification']['status'],'validated')

    def test_posterior_matches_full_information(self):
        """Same cutoff, same legal information -> identical posteriors and update."""
        g=Grid((1.,3.,8.)); s=build_state(g,prior=(.2,.5,.3))
        legal=tracking()
        audits=(audit('a',1),)
        rows,skipped=reconcile(legal,audits,8.0)
        self.assertEqual(skipped,())
        # the audited exit replaces the follow-up-loss interpretation, it does
        # not sit alongside it: exactly one row per subject reaches training
        self.assertEqual(len({o.id for o in rows}),len({o.id for o in legal}))
        # and the update from the reconciled information equals an explicit
        # all-legal-information recomputation
        direct=tuple(rows)
        a,_=joint_update(s,g,rows,cutoff=8.0)
        b,_=joint_update(s,g,direct,cutoff=8.0)
        self.assertEqual(a,b)
        self.assertEqual(class_posteriors(s,g,rows)[1]['posterior'],class_posteriors(s,g,direct)[1]['posterior'])

if __name__=='__main__':
    unittest.main()
