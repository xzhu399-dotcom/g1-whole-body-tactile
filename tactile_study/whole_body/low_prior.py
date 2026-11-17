"""Family-wide topology and broad feature ranges, independent of realization."""
from tactile_study.uncertain_map.coarse_prior import public_prior as previous_prior, prior_sha256


def public_prior(family):
    if family not in ('C01', 'C02', 'C03'):
        raise ValueError('Expected a low-posture family')
    prior = previous_prior(family)
    prior['schema'] = 'whole_body_confined_coarse_prior_v1'
    prior['map_id'] = family+'-WHOLE-BODY-SHARED'
    prior['unknown_features'] += ['partial body-height intrusions', 'which local side permits body clearance']
    if family != 'C02':
        prior['unknown_features'] += ['rounded low debris', 'partial underslung/overhead protrusions']
        prior['local_floor_obstacle_height_range_m'] = [.08, .20]
        prior['local_overhead_clearance_range_m'] = [.28, .75]
        prior['clearance_range_m'] = [.28, 1.10 if family == 'C03' else .75]
    prior['information_contract']['coverage_study'] = 'Same prior, motion primitives and geometry in both tactile-coverage conditions; only environmental skin availability differs'
    return prior
