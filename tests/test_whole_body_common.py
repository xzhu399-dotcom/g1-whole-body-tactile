import copy
import math
from types import SimpleNamespace
import unittest

import numpy as np

from tactile_study.whole_body.common import (
    NavigationUncertainty, anatomical_region, prepare_skin, support_skin, filter_skin)


def hit(part, normal, *, is_support=True):
    return {'body_part': part, 'side': 'center', 'normal_base': list(normal),
            'point_base_m': [0., 0., -.1], 'point_link_m': [.04, 0., .2],
            'force_n': 20., 'is_support': is_support, 'robot_link_name': 'torso_link',
            'taxel_id': 'test'}


def increment(dt=.02):
    return {'dt_s': dt, 'delta_body_xy_m': [.004, -.001], 'delta_yaw_rad': .001,
            'delta_height_m': .0001, 'base_height_estimate_m': .74,
            'translation_std_m': .0002, 'yaw_std_rad': .0001,
            'estimated_travel_m': .1, 'status': 'current_contact_jacobian'}


class WholeBodyInformationBoundaryTests(unittest.TestCase):
    def test_upward_chest_contact_cannot_leak_through_shared_stance(self):
        original = [hit('torso', [0, 0, 1]), hit('thigh', [0, 0, 1]),
                    hit('hand', [0, 0, 1]), hit('forearm', [0, 0, 1])]
        saved = copy.deepcopy(original)
        prepared = prepare_skin(original)
        self.assertEqual(original, saved)
        self.assertEqual([h['body_part'] for h in support_skin(prepared)], ['hand', 'forearm'])
        self.assertEqual([h['body_part'] for h in filter_skin(prepared, 'distal_only')], ['hand'])
        self.assertEqual(len(filter_skin(prepared, 'whole_body')), 4)
        self.assertFalse(prepared[0]['is_support'])
        self.assertFalse(prepared[1]['is_support'])

    def test_no_strategy_can_change_physical_sensor_records(self):
        original = prepare_skin([hit('shoulder', [-1, 0, 0], is_support=False), hit('foot', [0, 0, 1])])
        result = filter_skin(original, 'whole_body')
        result[0]['normal_base'][0] = 1000
        self.assertEqual(original[0]['normal_base'][0], -1)
        with self.assertRaises(ValueError):
            filter_skin(original, 'typo')

    def test_chest_and_back_stay_anatomical_during_prone_rotation(self):
        # Rotate anatomical +X toward gravity-down, as for a prone torso.
        angle = math.pi/2
        rot = np.array([[math.cos(angle), 0., math.sin(angle)], [0., 1., 0.],
                        [-math.sin(angle), 0., math.cos(angle)]])
        fake = SimpleNamespace(model=SimpleNamespace(body=lambda name: SimpleNamespace(id=0)),
                               shadow=SimpleNamespace(xmat=np.array([rot.reshape(-1)])))
        chest = hit('torso', rot @ np.array([-1., 0., 0.]))
        back = hit('torso', rot @ np.array([1., 0., 0.]))
        rows = prepare_skin([chest, back], fake)
        self.assertEqual([h['anatomical_region'] for h in rows], ['chest', 'back'])
        self.assertTrue(all(not h['is_support'] for h in rows))
        self.assertEqual(anatomical_region('torso', 'center', [0,0,0], [-1,-1,-1]), 'torso_edge')

    def test_nominal_has_no_numerical_or_input_side_effect(self):
        source = increment()
        saved = copy.deepcopy(source)
        result = NavigationUncertainty(7, 'nominal').apply_increment(0., source)
        self.assertEqual(result, saved)
        result['delta_body_xy_m'][0] = 100
        self.assertEqual(source, saved)

    def test_matched_disturbance_prefix_is_independent_of_motion(self):
        a = NavigationUncertainty(21, 'drift')
        b = NavigationUncertainty(21, 'drift')
        for step in range(30):
            ia, ib = increment(), increment()
            ib['delta_yaw_rad'] += .08
            ib['delta_body_xy_m'][0] *= 2
            ra, rb = a.apply_increment(step*.02, ia), b.apply_increment(step*.02, ib)
            self.assertAlmostEqual(ra['delta_yaw_rad']-ia['delta_yaw_rad'],
                                   rb['delta_yaw_rad']-ib['delta_yaw_rad'], places=14)
            self.assertAlmostEqual(rb['delta_body_xy_m'][0], 2*ra['delta_body_xy_m'][0], places=14)
            self.assertEqual(ra['delta_body_xy_m'][1], rb['delta_body_xy_m'][1])
            self.assertEqual(ra['base_height_estimate_m'], ia['base_height_estimate_m'])
            self.assertEqual(ra['delta_height_m'], ia['delta_height_m'])
            self.assertNotIn('clean_increment', ra)
            self.assertNotIn('heading_bias', ra['navigation_uncertainty'])

    def test_correlated_bias_uncertainty_grows_with_elapsed_time(self):
        model = NavigationUncertainty(4, 'drift')
        first = model.apply_increment(0., increment())
        final = None
        for step in range(1, 101):
            final = model.apply_increment(step*.02, increment())
        self.assertGreater(final['yaw_std_rad'], first['yaw_std_rad'])
        self.assertGreater(final['translation_std_m'], first['translation_std_m'])
        self.assertFalse(model.contract()['changes_low_level_imu'])
        with self.assertRaises(ValueError):
            model.apply_increment(2., increment())


if __name__ == '__main__':
    unittest.main()
