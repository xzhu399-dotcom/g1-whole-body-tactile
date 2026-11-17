"""Shared walking-family information budget for distributed tactile exploration."""
from ..uncertain_map.coarse_prior import public_prior as previous, prior_sha256


def public_prior(family):
    if family not in ('W01','W02','W04'):
        raise ValueError('Walking families only')
    prior = previous(family)
    prior['map_id'] = family+'-WHOLE-BODY-SHARED-COARSE'
    prior['schema'] = 'g1_whole_body_coarse_prior_v1'
    prior['unknown_body_clearance_features'] = {
        'possible_features': ['wall bumper rail','projecting shelf','doorway shoulder panel'],
        'height_range_m': [.32, 1.18],
        'locations_dimensions_and_projection_depths': 'unknown',
        'motion_semantics': 'Compact arms in confined zones; bounded body-side probes and contact-conditioned release/turn. Head contact is protective only.'}
    prior['map_position_std_m'] = .30
    return prior
