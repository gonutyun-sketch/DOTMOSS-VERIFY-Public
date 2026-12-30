"""Another rule only explains a difference when every object of the scene can live with it."""
import json,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'src'),str(Path(__file__).resolve().parent)]
from test_hybrid import A,B,alerts,look,scene
from dotmoss_verify.hybrid import engine
FAR,OTHER=(-120.,60.,1500.),(180.,-80.,1500.)
half=lambda t,s:(t[0]+s*.5*t[2]/420,t[1]+s*.5*t[2]/420,t[2])
class Consistency(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory();self.addCleanup(d.cleanup);self.tmp=Path(d.name)
    def test_one_object_half_a_pixel_off_is_a_defect(self):
        """3.3 answered REVIEW here: it never measured the second object under the other rule."""
        r=look(*scene(self.tmp,[[(FAR,half(FAR,-1),None),(OTHER,OTHER,None)]]));self.assertEqual(r['decisions'],{(0,0):'REJECT',(0,1):'PASS'})
        self.assertTrue(r['rule_check'] and all(x['contradicted_by']==[(0,1)] for x in r['rule_check']));self.assertIn('contradict',alerts(r)[0]['hint'])
    def test_witness_in_another_image_counts(self):
        r=look(*scene(self.tmp,[[(FAR,half(FAR,-1),None)],[(OTHER,OTHER,None)]]));self.assertEqual(r['decisions'],{(0,0):'REJECT',(1,0):'PASS'})
    def test_object_alone_stays_review(self):
        r=look(*scene(self.tmp,[[(FAR,half(FAR,-1),None)]]));self.assertEqual(r['status'],'REVIEW');self.assertIn('One object alone',alerts(r,'convention')[0]['hint'])
    def test_all_objects_under_the_other_rule_stay_review(self):
        r=look(*scene(self.tmp,[[(FAR,FAR,None),(OTHER,OTHER,None)]],rule=(0.,0.)));self.assertEqual(r['status'],'REVIEW');self.assertFalse(alerts(r))
        self.assertIn('integer pixel centres',alerts(r,'convention')[0]['fits'])
    def test_near_object_that_fits_both_rules_is_no_witness(self):
        """The near object passes under the wrong declaration but must not turn the far one into a defect."""
        near,far=(40.,-20.,420.),(-123.,57.,1450.);r=look(*scene(self.tmp,[[(far,far,None),(near,near,None)]],rule=(0.,0.)));self.assertFalse(alerts(r));self.assertEqual(r['decisions'][0,0],'REVIEW')
    def boxes(self,keys,which):
        s,m=scene(self.tmp,[[(A,A,None),(B,B,None)]]);p=s/'scene_gt_info.json';d=json.loads(p.read_text())
        for i in which:
            for k in keys:d['0'][i][k][2]+=1;d['0'][i][k][3]+=1
        p.write_text(json.dumps(d));return look(s,m),look(s,None)
    def test_box_rule_needs_every_box(self):
        for r in self.boxes(('bbox_obj','bbox_visib'),(0,)):self.assertEqual(r['status'],'FAIL');self.assertEqual(r['decisions'][0,0],'REJECT');self.assertEqual(r['rule_check'][0]['contradicted_by'],[(0,1)])
    def test_box_rule_needs_both_boxes_of_an_object(self):
        self.assertEqual(self.boxes(('bbox_obj',),(0,1))[0]['status'],'FAIL')
    def test_box_rule_for_all_stays_review(self):
        self.assertEqual(self.boxes(('bbox_obj','bbox_visib'),(0,1))[0]['status'],'REVIEW')
    def test_contradiction_rule(self):
        for a,b,want in ((.1,1.2,True),(.9,1.01,True),(.1,.6,True),(.4,.6,False),(.05,.3,False)):self.assertEqual(engine.contradicts(a,b),want)
if __name__=='__main__':unittest.main()
