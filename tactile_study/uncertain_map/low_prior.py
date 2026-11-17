"""Shared low-task hints: geometry ranges, never the hidden realization."""
from copy import deepcopy


def additional_prior_fields(family):
    common = {
        'corridor_axis_xy': [1., 0.],
        'aperture_center_y_interval_m': [-.30, .30],
        'local_map_contract': 'Contacts create estimated local occupied patches; no simulator counterpart identity is used.',
        'goal_region': {'kind': 'broad_far_side_region', 'center_xy': [5.1, 0.], 'radius_m': .6},
        'conservative_posture_allowed': True,
    }
    cases = {
        'C01': {'corridor_half_width_range_m': [.85, 1.10],
                'uncertain_passage_x_interval_m': [.6, 4.8],
                'clearance_range_m': [.45, .70],
                'stage_order': ['prone entry', 'under a vehicle with uncertain lateral registration', 'prone exit'],
                'unknown_features': ['vehicle lateral center', 'wheel contact boundaries', 'exact underbody height and edges']},
        'C02': {'corridor_half_width_range_m': [.55, .80],
                'uncertain_passage_x_interval_m': [.7, 2.7],
                'clearance_range_m': [.85, 1.15],
                'goal_region': {'kind': 'broad_far_side_region', 'center_xy': [3.5, 0.], 'radius_m': .6},
                'stage_order': ['upright approach', 'feet-supported crouch through uncertain opening', 'upright recovery'],
                'unknown_features': ['opening lateral center', 'clearance', 'front and far obstruction edges']},
        'C03': {'corridor_half_width_range_m': [.55, .85],
                'uncertain_passage_x_interval_m': [.7, 4.4],
                'clearance_range_m': [.50, 1.10],
                'stage_order': ['prone entry', 'low bars', 'offset obstruction with unknown free side', 'prone exit'],
                'unknown_features': ['post and rail side', 'bar positions and heights', 'required lateral alignment'],
                'aperture_center_y_interval_m': [-.40, .40]},
    }
    if family not in cases:
        raise ValueError('Expected C01, C02 or C03')
    return deepcopy({**common, **cases[family]})


low_prior = additional_prior_fields
