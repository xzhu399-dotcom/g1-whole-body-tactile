import unittest
import numpy as np
from tactile_study.whole_body.walking import WalkingNavigator, compact_arms
from tactile_study.whole_body.walking_prior import public_prior


def belief(x=0.,y=0.,yaw=0.):
    return {'mean_xy_yaw':[x,y,yaw],'covariance_se2':np.diag([.01,.01,.01]).tolist()}


def cue(normal=(0.,-1.,0.),part='shoulder'):
    return {'body_part':part,'side':'left','point_base_m':[.01,.22,.30],
            'point_link_m':[.01,.04,0.],'normal_base':list(normal),'force_n':10.,
            'is_support':False,'anatomical_region':part}


class TestWholeBodyWalking(unittest.TestCase):
    def test_timeout_without_motion_is_not_free_sweep(self):
        n=WalkingNavigator(public_prior('W01'),'W01')
        n.update(5.6,belief(),[]);n.update(7.2,belief(.02,0.),[])
        e=[e for e in n.events if e['kind']=='bounded_body_probe_budget_termination'][-1]
        self.assertFalse(e['measured_sweep_completed']);self.assertIsNone(n.clear_body_probe)

    def test_measured_sweep_is_limited_evidence(self):
        n=WalkingNavigator(public_prior('W01'),'W01')
        n.update(5.6,belief(),[]);n.update(7.2,belief(.06,.07,.06),[])
        e=[e for e in n.events if e['kind']=='bounded_body_probe_budget_termination'][-1]
        self.assertTrue(e['measured_sweep_completed']);self.assertIn('unknown',e['no_touch_interpretation'])

    def test_old_wall_does_not_overwrite_committed_turn(self):
        n=WalkingNavigator(public_prior('W01'),'W01');front=cue((-1.,0.,0.))
        n.wall_task(6.,np.zeros(3),[front],[front],[],10.)
        target=n.corner_target
        side=cue();n.wall_task(6.2,np.zeros(3),[side],[],[side],10.)
        self.assertAlmostEqual(target,-np.pi/2);self.assertEqual(n.corner_target,target)

    def test_measurement_event_preserves_anatomy_without_decision_count(self):
        n=WalkingNavigator(public_prior('W01'),'W01');n.update(1.,belief(),[cue()])
        e=[e for e in n.events if e['kind']=='body_region_acquires_new_clearance_cell'][0]
        self.assertFalse(e['tactile_triggered']);self.assertEqual(e['body_part'],'shoulder')
        self.assertIn('point_link_m',e)

    def test_compact_arm_ramp_is_bounded(self):
        low=compact_arms(0);mid=compact_arms(3.5);high=compact_arms(8)
        for key in low:
            self.assertLessEqual(min(low[key],high[key])-1e-12,mid[key])
            self.assertGreaterEqual(max(low[key],high[key])+1e-12,mid[key])

    def test_exit_gap_is_tested_laterally_without_turning_past_it(self):
        n=WalkingNavigator(public_prior('W02'),'W02');n.mode='trace_exit_boundary_with_body'
        n.scan_direction=-1.;n.scan_plane=3.5;n.last_front_boundary_t=7.
        n.last_front_boundary_point=np.array([3.5,.5]);n.last_boundary_cue=cue()
        command,phase=n.exit_task(9.,np.array([3.2,.1,-np.pi/2]),[],[],0.)
        self.assertEqual(phase,'test_lateral_body_clearance_through_exit')
        self.assertAlmostEqual(command[0],0.);self.assertGreater(command[1],.10)
        self.assertEqual(command[2],0.)

    def test_front_body_touch_reverses_trace_before_uncertain_extent(self):
        n=WalkingNavigator(public_prior('W02'),'W02');n.mode='trace_exit_boundary_with_body'
        n.scan_direction=-1.;front=cue((-1.,0.,0.),part='shin')
        _,phase=n.exit_task(9.,np.array([3.2,-1.,-np.pi/2]),[front],[front],10.)
        self.assertEqual(phase,'turn_to_trace_exit_boundary');self.assertEqual(n.scan_direction,1.)
        self.assertTrue(n.events[-1]['tactile_triggered'])

    def test_unknown_fixture_layout_not_in_prior(self):
        for family in ['W01','W02','W04']:
            p=public_prior(family)
            self.assertNotIn('variant',p);self.assertNotIn('topology_hint',p)
            self.assertEqual(p['unknown_body_clearance_features']['locations_dimensions_and_projection_depths'],'unknown')

if __name__=='__main__':unittest.main()
