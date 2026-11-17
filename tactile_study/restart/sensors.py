"""Robot-local ideal skin plus imperfect encoder/IMU/stance odometry.

Simulator root position/yaw are used only by the transducer to express a native
contact in its own robot-link frame. They never enter the public packet or the
odometry estimator. The kinematic shadow has zero root translation and zero yaw.
"""
from dataclasses import asdict, dataclass
import math
import mujoco
import numpy as np

from ..sim import collision_inventory
from ..walking import gravity_orientation


def rpy_quaternion(roll, pitch, yaw=0.):
    cr, sr = np.cos(roll/2), np.sin(roll/2)
    cp, sp = np.cos(pitch/2), np.sin(pitch/2)
    cy, sy = np.cos(yaw/2), np.sin(yaw/2)
    return np.array([cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
                     cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy])


@dataclass(frozen=True)
class SensorConfig:
    taxel_pitch_m: float = .01
    encoder_std_rad: float = .0002
    encoder_velocity_std_rad_s: float = .002
    gravity_std: float = .001
    gyro_std_rad_s: float = .003
    gyro_bias_rad_s: float = .002
    force_threshold_n: float = 1.
    support_threshold_n: float = 8.
    odometry_scale_bias: float = .015
    maximum_airborne_prediction_s: float = .12


def gravity_heading_rotation(gravity_body, navigation_axis='body_x'):
    """Body-to-level-frame rotation with a selected horizontal heading axis.

    Body +Z is a well-conditioned forward axis for the prone crawl controller;
    body +X is used for upright walking. No absolute yaw enters this operation.
    """
    if navigation_axis not in ('body_x', 'body_z'):
        raise ValueError('navigation_axis must be body_x or body_z')
    up = -np.asarray(gravity_body, dtype=float)
    up /= np.linalg.norm(up)
    heading = np.array([1., 0., 0.]) if navigation_axis == 'body_x' else np.array([0., 0., 1.])
    forward = heading-up*np.dot(up, heading)
    valid = np.linalg.norm(forward) > .25
    if not valid:
        # Keep finite kinematics, but explicitly invalidate this heading choice.
        alternative = np.array([0., 0., 1.]) if navigation_axis == 'body_x' else np.array([1., 0., 0.])
        forward = alternative-up*np.dot(up, alternative)
    forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)
    return np.stack((forward, left, up)), bool(valid)


class RobotLocalSensors:
    """The sole MuJoCo-to-robot-sensor boundary, separate from the navigator."""
    def __init__(self, model, *, seed=1, config=None, navigation_axis='body_x'):
        self.model = model
        self.config = config or SensorConfig()
        if navigation_axis not in ('body_x', 'body_z'):
            raise ValueError('navigation_axis must be body_x or body_z')
        self.navigation_axis = navigation_axis
        self.rng = np.random.default_rng(seed)
        self.shadow = mujoco.MjData(model)
        self.inventory = [r for r in collision_inventory(model) if r['collision_enabled']]
        self.regions = {r['geom_id']: r for r in self.inventory}
        self.joints = np.array([i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE])
        self.qadr = model.jnt_qposadr[self.joints]
        self.vadr = model.jnt_dofadr[self.joints]
        self.gyro_bias = self.rng.normal(0, self.config.gyro_bias_rad_s, 3)

    def proprioception(self, data):
        positions = data.qpos[self.qadr] + self.rng.normal(0, self.config.encoder_std_rad, len(self.qadr))
        gravity = gravity_orientation(data.qpos[3:7]) + self.rng.normal(0, self.config.gravity_std, 3)
        gravity /= np.linalg.norm(gravity)
        roll = float(math.atan2(-gravity[1], -gravity[2]))
        pitch = float(math.asin(np.clip(gravity[0], -1, 1)))
        gyro = data.qvel[3:6] + self.gyro_bias + self.rng.normal(0, self.config.gyro_std_rad_s, 3)
        velocities = data.qvel[self.vadr] + self.rng.normal(0, self.config.encoder_velocity_std_rad_s, len(self.vadr))
        _, heading_valid = gravity_heading_rotation(gravity, self.navigation_axis)
        packet = {'joint_positions_rad': positions.tolist(), 'joint_velocities_rad_s': velocities.tolist(),
                  'imu_gravity_body': gravity.tolist(), 'imu_angular_velocity_body_rad_s': gyro.tolist(),
                  'imu_roll_pitch_rad': [roll, pitch], 'navigation_axis': self.navigation_axis,
                  'heading_axis_valid': heading_valid}
        self.set_proprioception(packet)
        return packet

    def set_proprioception(self, packet):
        """Rebuild relative kinematics using only a recorded permitted packet."""
        self.shadow.qpos[:] = self.model.qpos0
        self.shadow.qpos[:3] = 0.
        if packet.get('navigation_axis', self.navigation_axis) != self.navigation_axis:
            raise ValueError('Recorded packet uses a different navigation axis')
        rotation, _ = gravity_heading_rotation(packet['imu_gravity_body'], self.navigation_axis)
        mujoco.mju_mat2Quat(self.shadow.qpos[3:7], rotation.reshape(-1))
        self.shadow.qpos[self.qadr] = packet['joint_positions_rad']
        mujoco.mj_kinematics(self.model, self.shadow)
        mujoco.mj_comPos(self.model, self.shadow)

    def localize_taxel(self, body_id, point_link, normal_link):
        rotation = self.shadow.xmat[body_id].reshape(3, 3)
        return rotation @ point_link + self.shadow.xpos[body_id], rotation @ normal_link

    def read_contacts(self, data, step):
        """Return native truth rows, surface truth rows, and LOCAL skin records.

        The first two outputs belong exclusively to the recorder/evaluator.
        No counterpart ID or world point occurs in the third output.
        """
        native, surface, local = [], [], []
        for index in range(data.ncon):
            c = data.contact[index]
            a, b = map(int, c.geom)
            force = np.zeros(6); mujoco.mj_contactForce(self.model, data, index, force)
            native.append([index, a, b, float(c.dist), int(c.efc_address), c.pos.tolist(), c.frame[:3].tolist(), force.tolist()])
            if (a in self.regions) == (b in self.regions) or c.dist > 0 or force[0] <= 0:
                continue
            gid = a if a in self.regions else b
            region = self.regions[gid]; bid = int(self.model.geom_bodyid[gid])
            rotation = data.xmat[bid].reshape(3, 3)
            point_link = rotation.T @ (c.pos-data.xpos[bid])
            reaction = c.frame[:3] * (-1 if gid == a else 1)
            normal_link = rotation.T @ reaction
            taxel = np.round(point_link/self.config.taxel_pitch_m)*self.config.taxel_pitch_m
            local_point, local_normal = self.localize_taxel(bid, taxel, normal_link)
            support_part = region['body_part'] in ('foot', 'ankle') or self.navigation_axis == 'body_z'
            support = support_part and local_normal[2] >= .7
            row = {'time_s': float(data.time), 'step': step, 'contact_index': index,
                   'body_part': region['body_part'], 'side': region['side'], 'geom_id': gid,
                   'geom_name': region['geom_name'], 'body_name': region['body_name'],
                   'point_world_m': c.pos.tolist(), 'point_body_local_m': point_link.tolist(),
                   'point_geom_local_m': (data.geom_xmat[gid].reshape(3,3).T@(c.pos-data.geom_xpos[gid])).tolist(),
                   'taxel_body_local_m': taxel.tolist(), 'normal_body_local': normal_link.tolist(),
                   'normal_force_n': float(force[0]), 'reaction_normal_world': reaction.tolist(),
                   'distance_m': float(c.dist), 'is_support': bool(support)}
            surface.append(row)
            if force[0] >= self.config.force_threshold_n:
                local.append({'body_part': region['body_part'], 'side': region['side'],
                    'point_base_m': local_point.tolist(), 'normal_base': local_normal.tolist(),
                    'force_n': float(force[0]), 'is_support': bool(support),
                    'taxel_id': region['body_name']+':'+','.join(map(str,np.round(taxel/self.config.taxel_pitch_m).astype(int))),
                    'robot_link_name': region['body_name'], 'point_link_m': taxel.tolist()})
        return native, surface, local

    def public_contacts(self, local_records):
        from .localization import LocalContact
        keys = ('body_part', 'side', 'point_base_m', 'normal_base', 'force_n', 'taxel_id', 'is_support')
        return [LocalContact(**{k: row[k] for k in keys}) for row in local_records]


class StanceOdometry:
    """Integrate current support-point Jacobian velocity without root state.

    Imperfect stance/no-slip assumptions, encoder noise and scale bias are
    deliberately retained. Estimated world height is integrated from these same
    relative measurements; mapped stair height is never queried here. Reusing a
    heel taxel throughout a rolling foot stance is deliberately avoided.
    """
    def __init__(self, sensors, *, initial_ground_height=0., flat_support_height_constraint=False):
        self.sensors = sensors
        self.ground_height = float(initial_ground_height)
        self.flat_support_height_constraint = bool(flat_support_height_constraint)
        self.height = None
        self.previous_time = None
        self.velocity = np.zeros(3)
        self.airborne_time = 0.
        self.travel = 0.

    def update(self, time_s, proprio, local_records):
        time_s = float(time_s)
        dt = 0. if self.previous_time is None else time_s-self.previous_time
        if dt < 0: raise ValueError('Odometry time must be monotonic')
        self.previous_time = time_s
        self.sensors.set_proprioception(proprio)
        gyro = np.asarray(proprio['imu_angular_velocity_body_rad_s'])
        body_rotation, yaw_valid = gravity_heading_rotation(proprio['imu_gravity_body'], self.sensors.navigation_axis)
        heading_body = np.array([1., 0., 0.]) if self.sensors.navigation_axis == 'body_x' else np.array([0., 0., 1.])
        heading = body_rotation@heading_body
        heading_derivative = body_rotation@np.cross(gyro, heading_body)
        yaw_rate = (heading[0]*heading_derivative[1]-heading[1]*heading_derivative[0])/max(.0625, float(np.dot(heading[:2], heading[:2])))
        dyaw = float(np.clip(yaw_rate*dt,-.15,.15))
        c,s = math.cos(dyaw),math.sin(dyaw)
        rotation = np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        candidates = {}
        for hit in local_records:
            if hit['is_support'] and hit['force_n'] >= self.sensors.config.support_threshold_n:
                candidates.setdefault(hit['robot_link_name'], []).append(hit)
        increments, weights = [], []
        joint_velocity = np.asarray(proprio['joint_velocities_rad_s'])
        angular_velocity = body_rotation@gyro
        for name, hits in candidates.items():
            body_id = self.sensors.model.body(name).id
            force_weights = np.asarray([min(h['force_n'], 300.) for h in hits])
            local_point = np.average([h['point_link_m'] for h in hits], axis=0, weights=force_weights)
            current, _ = self.sensors.localize_taxel(body_id, local_point, np.array([0,0,1.]))
            jacobian = np.zeros((3, self.sensors.model.nv))
            mujoco.mj_jac(self.sensors.model, self.sensors.shadow, jacobian, None, current, body_id)
            # FK joint velocity plus body angular velocity is the contact-point
            # velocity relative to base translation. Sticking contact sets its
            # world velocity to zero, giving the inferred base velocity.
            relative_velocity = jacobian[:, self.sensors.vadr]@joint_velocity+np.cross(angular_velocity, current)
            increments.append(-relative_velocity*dt)
            weights.append(min(float(force_weights.sum()), 600.))
        initialized_height_now = self.height is None and bool(candidates)
        if initialized_height_now:
            self.height = self.ground_height-float(np.median([h['point_base_m'][2] for hits in candidates.values() for h in hits]))
        if increments:
            delta = np.average(increments,axis=0,weights=weights)
            delta[:2] *= 1.+self.sensors.config.odometry_scale_bias
            self.airborne_time = 0.
            if dt:
                self.velocity = .6*(rotation.T@self.velocity)+.4*delta/dt
            disagreement = float(np.max(np.linalg.norm(np.asarray(increments)-delta,axis=1)))
            status = 'current_contact_jacobian'
        else:
            self.airborne_time += dt
            self.velocity = rotation.T@self.velocity
            delta = self.velocity*dt if self.airborne_time <= self.sensors.config.maximum_airborne_prediction_s else np.zeros(3)
            disagreement = .02*dt
            status = 'short_no_stance_velocity_prediction' if self.airborne_time <= self.sensors.config.maximum_airborne_prediction_s else 'no_stance_unobservable'
        if self.height is not None and not initialized_height_now:
            self.height += float(delta[2])
        height_source = 'integrated_support_jacobian'
        if self.flat_support_height_constraint and candidates:
            # Explicit task prior, valid only when accepted support is on one
            # known planar floor. Never enable for stairs or elevated support.
            # This is measured local skin height + declared prior floor, not a
            # query of simulator floor identity, actual height, or root pose.
            self.height = self.ground_height-float(np.median([h['point_base_m'][2] for hits in candidates.values() for h in hits]))
            height_source = 'explicit_prior_flat_support_plane'
        self.travel += float(np.linalg.norm(delta[:2]))
        # Velocity is measured in the current heading frame. Return an interval
        # midpoint-frame increment for the particle filter's midpoint rotation.
        half_c, half_s = math.cos(dyaw/2), math.sin(dyaw/2)
        midpoint_xy = [half_c*delta[0]-half_s*delta[1], half_s*delta[0]+half_c*delta[1]]
        return {'delta_body_xy_m': midpoint_xy, 'delta_yaw_rad': dyaw, 'delta_height_m': float(delta[2]),
                'translation_frame': 'midpoint_gravity_aligned_base',
                'base_height_estimate_m': self.height, 'dt_s': dt, 'status':status,
                'height_source': height_source,
                'stance_sides': sorted({h['side'] for hits in candidates.values() for h in hits}),
                'support_links': sorted(candidates), 'stance_disagreement_m':disagreement,
                'translation_std_m': max(.0002, .02*np.linalg.norm(delta[:2])+.2*disagreement + (.003 if not increments else 0)),
                'yaw_std_rad': max(.0001, .004*math.sqrt(max(dt,0.))), 'yaw_coordinate_valid':yaw_valid,
                'height_std_m': .02 if self.flat_support_height_constraint and candidates else .015+.005*self.travel,
                'estimated_travel_m':self.travel}
