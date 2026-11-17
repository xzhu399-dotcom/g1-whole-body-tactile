"""Bounded, contact-terminated exploration using the available whole-body skin.

The same nominal arm posture and bounded probes are used in both masks. A
contact changes a route or probe state; a held patch is not rewarded every frame.
No simulator or realized scene geometry is available in this module.
"""
import math
import numpy as np
from ..uncertain_map.walking import WalkingNavigator as BaseNavigator
from ..restart.navigation import rotate, wrap

BROAD_PARTS = {'head','torso','pelvis','shoulder','upper_arm','forearm','hip','thigh','shin'}


def compact_arms(t):
    a=float(np.clip((t-2.)/3.,0.,1.))
    result={}
    for side,sign in (('left',1),('right',-1)):
        # Narrow, relaxed arms preserve upper-body access to protrusions above
        # wrist height; they are not extended as a substitute for a body probe.
        defaults={'shoulder_pitch':.35,'shoulder_roll':sign*.18,'shoulder_yaw':0.,'elbow':.87,'wrist_roll':0.}
        goal={'shoulder_pitch':.15,'shoulder_roll':sign*.04,'shoulder_yaw':0.,'elbow':1.60,'wrist_roll':0.}
        for name,value in goal.items():
            result[side+'_'+name+'_joint']=defaults[name]+a*(value-defaults[name])
    return result


class HeightStratifiedBoundaryMap:
    def __init__(self):
        self.cells={}

    def update(self,t,belief,contacts):
        pose=np.asarray(belief['mean_xy_yaw']); cov=np.asarray(belief['covariance_se2'])
        for c in contacts:
            if c['force_n']<1.: continue
            xy=pose[:2]+rotate(c['point_base_m'][:2],pose[2])
            n=rotate(c['normal_base'][:2],pose[2])
            region=c.get('anatomical_region',c['body_part'])
            # Robot-relative height is not an exact global elevation map.
            height_band=int(np.floor(c['point_base_m'][2]/.12))
            key=(*np.floor(xy/.08).astype(int),height_band)
            old=self.cells.get(key)
            self.cells[key]={'point_xy_m':xy.tolist(),'normal_xy':n.tolist(),
                'normal_base':list(c['normal_base']),'point_base_height_m':float(c['point_base_m'][2]),
                'source_body_part':c['body_part'],'anatomical_region':region,
                'last_seen_s':float(t),'observations':1 if old is None else old['observations']+1,
                'pose_uncertainty_m':float(np.sqrt(np.trace(cov[:2,:2])))}
        self.cells={k:v for k,v in self.cells.items() if t-v['last_seen_s']<35.}

    def blocked(self,position,radius=.32):
        return any(np.linalg.norm(np.asarray(c['point_xy_m'])-position)<radius for c in self.cells.values())

    def snapshot(self):
        return {'schema':'height_stratified_contact_memory_v1','cells':list(self.cells.values()),
            'unobserved_space':'unknown','free_space_from_absence_of_contact':False,
            'source':'local skin transformed by estimated pose; heights remain relative to sensed body frame',
            'limitation':'Local uncertain contact sketch, not a complete or calibrated global 3D map'}


class WalkingNavigator(BaseNavigator):
    def __init__(self,prior,family):
        super().__init__(prior,family)
        self.map=HeightStratifiedBoundaryMap()
        self.current_cue=None
        self.current_hits=[]
        self.body_probe=None
        self.last_body_probe=-10.
        self.body_release_until=-1.
        self.body_release=np.zeros(2)
        self.last_region_cells={}
        self.body_probe_count=0
        self.body_probe_contacts=0
        self.last_region_event=-10.
        self.corner_target=None
        self.corner_completed=False
        self.clear_body_probe=None
        self.last_front_boundary_t=-100.
        self.last_front_boundary_point=None
        self.exit_turn_target=None
        self.exit_probe_origin=None
        self.body_release_yaw=0.
        self.last_side_cue=None
        self.last_boundary_cue=None
        self.exit_probe_started=-1.

    def event(self,t,kind,tactile=False,**extra):
        if tactile and self.current_cue is not None:
            c=self.current_cue
            extra.setdefault('body_part',c['body_part'])
            extra.setdefault('contributing_body_regions',sorted({h.get('anatomical_region',h['body_part']) for h in self.current_hits}))
            extra.setdefault('attribution_scope','Primary measured cue plus contemporaneous contributing regions; not an isolated patch intervention')
            extra.setdefault('anatomical_region',c.get('anatomical_region',c['body_part']))
            extra.setdefault('side',c['side'])
            extra.setdefault('point_link_m',c.get('point_link_m'))
            extra.setdefault('normal_base',c['normal_base'])
            extra.setdefault('cue_force_n',c['force_n'])
            extra.setdefault('cue_measurement_time_s',c.get('measurement_time_s'))
            extra.setdefault('support_classified_measurement',bool(c.get('measurement_is_support',c['is_support'])))
        return super().event(t,kind,tactile,**extra)

    def navigation_hits(self,contacts):
        result=[]
        for c in contacts:
            if c['force_n']<1.: continue
            eligible_brace=(c['body_part'] in BROAD_PARTS and c['body_part']!='head'
                and c['point_base_m'][2]>-.25)
            if not c['is_support'] or eligible_brace:
                value=dict(c)
                value['measurement_is_support']=bool(c['is_support'])
                # This local planning copy admits an elevated body brace;
                # the recorded physical packet and common odometry are unchanged.
                value['is_support']=False
                result.append(value)
        return result

    def update(self,t,belief,contacts,**kwargs):
        hits=self.navigation_hits(contacts)
        for c in hits:c['measurement_time_s']=float(t)
        self.current_hits=hits
        self.current_cue=max(hits,key=lambda c:c['force_n']) if hits else None
        pose=np.asarray(belief['mean_xy_yaw'])
        previous_cells=set(self.map.cells)
        action=super().update(t,belief,hits,**kwargs)
        new_cells=set(self.map.cells)-previous_cells
        broad=[c for c in hits if c['body_part'] in BROAD_PARTS and c['body_part']!='head']
        if broad and new_cells and t-self.last_region_event>.6:
            cue=max(broad,key=lambda c:c['force_n']); self.current_cue=cue
            self.last_region_event=t
            self.event(t,'body_region_acquires_new_clearance_cell',False, measurement_source='body_skin',
                new_contact_cells=len(new_cells),body_part=cue['body_part'],anatomical_region=cue.get('anatomical_region',cue['body_part']),
                point_link_m=cue.get('point_link_m'),decision='Retain a new local measurement; not counted as a discrete route decision')
        head=[c for c in hits if c['body_part']=='head' and c['force_n']>3.]
        if head and t>5.:
            self.current_cue=max(head,key=lambda c:c['force_n'])
            if t>self.body_release_until:
                self.body_release_until=t+.4;self.body_release=np.array([-.10,0.])
                self.body_release_yaw=float(action['command_body_velocity'][2])
                self.event(t,'head_contact_protective_release',True,deliberate_head_probe=False)
        # Explicit exploration: up to1.6s or10cm measured lateral travel, then
        # release. A first/new touch terminates the probe immediately.
        eligible=(self.family=='W01' and action['phase']=='follow_contact_learned_wall') or (
            self.family=='W02' and action['phase'] in ('acquire_side_boundary','follow_side_toward_exit_wall')
            and pose[1]>1.05)
        aligned=abs(wrap(self.wall_heading-pose[2]))<.25 if self.family=='W01' else abs(wrap(pose[2]))<.25
        if t>5.5 and eligible and aligned and self.body_probe is None and t-self.last_body_probe>3.0 and t-self.last_touch>.6:
            self.body_probe={'start_s':float(t),'start_xy':pose[:2].copy(),'start_heading':float(pose[2])}
            self.last_body_probe=t;self.body_probe_count+=1
            self.event(t,'bounded_body_side_probe_started',False,
                duration_limit_s=1.6,estimated_lateral_travel_limit_m=.10,
                rationale='Acquire uncertain nearby boundary with compact arms and bounded yaw/lateral sweep')
        if self.body_probe is not None:
            elapsed=t-self.body_probe['start_s']
            travel=rotate(pose[:2]-self.body_probe['start_xy'],-self.body_probe['start_heading'])
            probe_hits=[c for c in hits if c['force_n']>3.]
            if probe_hits:
                self.current_cue=max(probe_hits,key=lambda c:c['force_n'])
                n=np.asarray(self.current_cue['normal_base'][:2]);length=np.linalg.norm(n)
                self.body_release=n/max(length,1e-9)*.10 if length>.1 else np.array([-.10,0.])
                self.body_release_until=t+.35;self.body_release_yaw=0.
                self.body_probe_contacts+=1
                self.event(t,'bounded_body_probe_contact_termination',True,
                    elapsed_s=float(elapsed),estimated_lateral_travel_m=float(travel[1]),
                    decision='Release along measured reaction and continue the contact-conditioned boundary route')
                self.body_probe=None
            elif elapsed>=1.6-1e-9 or abs(travel[1])>=.10:
                completed=bool(travel[1]>=.06 and abs(wrap(pose[2]-self.body_probe['start_heading']))<.20)
                self.clear_body_probe={'time_s':float(t),'pose_xy':pose[:2].copy(),'measured_sweep_m':float(travel[1])} if completed else None
                self.event(t,'bounded_body_probe_budget_termination',False,
                    elapsed_s=float(elapsed),estimated_lateral_travel_m=float(travel[1]),measured_sweep_completed=completed,
                    no_touch_interpretation='Measured swept body trajectory only; unseen space remains unknown' if completed else 'Inconclusive: requested body motion was not achieved')
                self.body_probe=None
            else:
                action['command_body_velocity']=[.055,.09,.10*math.sin(math.pi*elapsed/1.6)]
                action['phase']='bounded_shoulder_side_and_yaw_probe'
        if t<self.body_release_until:
            action['command_body_velocity']=[*self.body_release,self.body_release_yaw]
            action['phase']='contact_terminated_body_probe_release'
        action['body_probe_count']=self.body_probe_count
        action['body_probe_contact_terminations']=self.body_probe_contacts
        action['learned_boundary_cells']=len(self.map.cells)
        action['arms_scope']='Smooth compact-arm posture; deliberate exploration uses bounded whole-body lateral/yaw motion'
        return action

    def wall_task(self,t,pose,hits,front,side,total):
        relevant=side+front
        if relevant:
            cue=max(relevant,key=lambda c:c['force_n']);self.current_cue=cue
            n=rotate(cue['normal_base'][:2],pose[2]);n/=max(np.linalg.norm(n),1e-9)
            observed=wrap(math.atan2(n[1],n[0])+math.pi/2)
            # A committed corner is not overwritten by brushing the old wall
            # while physically rotating; require agreement with the new face.
            compatible=self.corner_target is None or abs(wrap(observed-self.corner_target))<.5
            if compatible:
                if not self.corner_completed and self.corner_target is None and abs(wrap(observed-self.wall_heading))>.65:
                    self.corner_target=observed;self.turn_committed=True
                    self.event(t,'body_contact_normal_commits_corner_turn',True,heading_rad=float(observed))
                if self.corner_target is None:
                    self.wall_heading=wrap(self.wall_heading+.20*wrap(observed-self.wall_heading))
                self.last_side_touch=t;self.last_side_pose=pose[:2].copy();self.last_side_cue=dict(cue)
                self.last_side_point=pose[:2]+rotate(cue['point_base_m'][:2],pose[2])
        if self.corner_target is None and not self.corner_completed and self.last_side_point is not None and self.clear_body_probe is not None:
            forward=rotate(pose[:2]-self.last_side_point,-self.wall_heading)[0]
            recent=(t-self.clear_body_probe['time_s']<.5)
            if recent and t-self.last_side_touch>1.0 and forward>.25:
                self.corner_target=wrap(self.wall_heading+math.pi/2);self.turn_committed=True
                self.probe_count+=1
                self.current_cue=self.last_side_cue
                self.event(t,'measured_body_sweep_starts_corner_hypothesis',True,
                    evidence='Previously touched wall followed by measured lateral body sweep and forward travel; candidate corner, not certified free space',
                    measured_sweep_m=self.clear_body_probe['measured_sweep_m'])
        if self.corner_target is None and not self.corner_completed and self.last_side_point is None and pose[0]>2.25:
            self.corner_target=math.pi/2;self.turn_committed=True
            self.event(t,'coarse_prior_default_bend_search',False)
        if self.corner_target is not None:
            error=wrap(self.corner_target-pose[2])
            if abs(error)<.20:
                self.wall_heading=self.corner_target;self.corner_target=None;self.corner_completed=True
                self.event(t,'measured_heading_completes_corner_turn',False)
            else:
                return np.array([.015,0.,np.clip(1.5*error,-.38,.38)]),'hold_committed_body_corner_turn'
        error=wrap(self.wall_heading-pose[2])
        return np.array([.13*max(0.,math.cos(error)) if abs(error)<.8 else .015,
                         -.025 if total>35. else 0.,np.clip(1.5*error,-.38,.38)]),'follow_contact_learned_wall'

    def exit_task(self,t,pose,hits,front,total):
        yaw0=np.clip(1.5*wrap(-pose[2]),-.38,.38)
        side_hits=[c for c in hits if c['normal_base'][1]<-.65 and c['force_n']>2.]
        if self.mode=='settle':
            self.mode='acquire_side_boundary'
            self.event(t,'choose_body_guided_room_boundary',False)
        if self.mode=='acquire_side_boundary':
            if side_hits or pose[1]>1.25:
                self.mode='follow_side_toward_exit_wall'
                if side_hits:self.current_cue=max(side_hits,key=lambda c:c['force_n'])
                self.event(t,'side_body_boundary_follow_started',bool(side_hits))
            else:
                return np.array([.12,.12,yaw0]),self.mode
        if self.mode=='follow_side_toward_exit_wall':
            if front or pose[0]>3.35:
                if front:
                    self.current_cue=max(front,key=lambda c:c['force_n'])
                    pts=[pose[:2]+rotate(c['point_base_m'][:2],pose[2]) for c in front]
                    self.scan_plane=float(np.median([p[0] for p in pts]))
                self.mode='turn_to_trace_exit_boundary';self.scan_direction=-1.
                self.exit_turn_target=-math.pi/2
                self.event(t,'front_body_touch_turns_to_tangent_trace',bool(front),
                    decision='Rotate to walk along the sensed wall rather than repeatedly drive the same patch into it')
            else:
                lateral=-.035 if side_hits and sum(c['force_n'] for c in side_hits)>25. else .012 if pose[1]<1.25 else 0.
                return np.array([.17 if abs(wrap(-pose[2]))<.5 else 0.,lateral,yaw0]),self.mode
        # Determine frontal boundary contact in the public map direction using
        # measured normals and estimated heading, not counterpart identity.
        boundary=[]
        for c in hits:
            n=rotate(c['normal_base'][:2],pose[2])
            if n[0]<-.7 and c['force_n']>2.:
                boundary.append(c)
        if boundary:
            cue=max(boundary,key=lambda c:c['force_n']);self.current_cue=cue
            point=pose[:2]+rotate(cue['point_base_m'][:2],pose[2])
            self.scan_plane=float(point[0]) if self.scan_plane is None else .9*self.scan_plane+.1*float(point[0])
            self.last_front_boundary_t=t;self.last_front_boundary_point=point.copy();self.last_boundary_cue=dict(cue)
        if self.mode=='test_lateral_body_clearance_through_exit':
            elapsed=t-self.exit_probe_started
            if boundary and elapsed>.30:
                self.mode='trace_exit_boundary_with_body'
                self.current_cue=max(boundary,key=lambda c:c['force_n'])
                self.event(t,'lateral_exit_probe_rejected_by_body_touch',True,
                    decision='Retain the newly touched boundary and resume tangential search')
            elif elapsed>8. and pose[0]-self.exit_probe_origin[0]<.35:
                self.mode='trace_exit_boundary_with_body'
                self.event(t,'lateral_exit_probe_motion_inconclusive',False,
                    estimated_outward_progress_m=float(pose[0]-self.exit_probe_origin[0]))
            else:
                # Sideways passage avoids translating past an opening during
                # the gait's broad turning arc. This remains a contact-tested
                # hypothesis, never a query of the hidden opening coordinates.
                velocity=rotate([.14,0.],-pose[2])
                error=wrap(self.scan_direction*math.pi/2-pose[2])
                return np.array([*velocity,np.clip(1.5*error,-.38,.38)]),self.mode
        if self.mode in ('turn_to_trace_exit_boundary','turn_into_candidate_exit'):
            error=wrap(self.exit_turn_target-pose[2])
            if abs(error)>.20:
                return np.array([0.,0.,np.clip(1.5*error,-.38,.38)]),self.mode
            if self.mode=='turn_into_candidate_exit':
                self.mode='test_body_clearance_through_exit';self.exit_probe_origin=pose[:2].copy();self.gap_until=t+7.
            else:
                self.mode='trace_exit_boundary_with_body';self.last_front_boundary_t=t
        if self.mode=='test_body_clearance_through_exit':
            if boundary and t<self.gap_until-.30:
                self.mode='turn_to_trace_exit_boundary';self.exit_turn_target=self.scan_direction*math.pi/2
                self.event(t,'candidate_exit_rejected_by_body_touch',True)
                return np.array([0.,0.,np.clip(1.5*wrap(self.exit_turn_target-pose[2]),-.38,.38)]),self.mode
            if t>self.gap_until and self.scan_plane is not None and pose[0]<self.scan_plane+.20:
                self.mode='turn_to_trace_exit_boundary';self.exit_turn_target=self.scan_direction*math.pi/2
                self.event(t,'exit_probe_motion_inconclusive',False)
            else:
                return np.array([.15,0.,yaw0]),self.mode
        if self.mode=='trace_exit_boundary_with_body':
            terminal_front=[c for c in front if c['force_n']>8.]
            if terminal_front or pose[1]<-1.3 and self.scan_direction<0 or pose[1]>1.3 and self.scan_direction>0:
                self.scan_direction*=-1.;self.exit_turn_target=self.scan_direction*math.pi/2
                self.mode='turn_to_trace_exit_boundary';self.last_front_boundary_point=None
                if terminal_front:self.current_cue=max(terminal_front,key=lambda c:c['force_n'])
                self.event(t,'front_body_boundary_reverses_tangent_search' if terminal_front else 'coarse_boundary_extent_reverses_search',bool(terminal_front))
                return np.array([0.,0.,np.clip(1.5*wrap(self.exit_turn_target-pose[2]),-.38,.38)]),self.mode
            travel=(pose[1]-self.last_front_boundary_point[1])*self.scan_direction if self.last_front_boundary_point is not None else 0.
            if self.scan_plane is not None and self.last_front_boundary_point is not None and t-self.last_front_boundary_t>.8 and travel>.28:
                self.mode='test_lateral_body_clearance_through_exit';self.exit_probe_started=t
                self.exit_probe_origin=pose[:2].copy();self.probe_count+=1
                self.current_cue=self.last_boundary_cue
                self.event(t,'body_boundary_gap_selects_exit_probe',True,
                    estimated_tangent_travel_since_touch_m=float(travel),
                    evidence='Observed boundary followed by measured tangential progression with no new contact; opening hypothesis only')
                velocity=rotate([.14,0.],-pose[2])
                return np.array([*velocity,0.]),self.mode
            heading=self.scan_direction*math.pi/2;error=wrap(heading-pose[2])
            toward_wall=1. if self.scan_direction<0 else -1.
            desired_x=(self.scan_plane-.23) if self.scan_plane is not None else 3.35
            lateral=toward_wall*float(np.clip(.6*(desired_x-pose[0]),-.035,.035))
            if total>35.:lateral=-toward_wall*.035
            return np.array([.13 if abs(error)<.5 else 0.,lateral,np.clip(1.5*error,-.38,.38)]),'trace_exit_boundary_with_body'
        return np.array([0.,0.,yaw0]),self.mode

    def clutter_task(self,t,pose,hits,front):
        if front: self.current_cue=max(front,key=lambda c:c['force_n'])
        return super().clutter_task(t,pose,hits,front)

    def output(self,t,command,arm_mode,phase,belief):
        if phase=='advance_through_unknown_space_with_guard_hands':
            phase='advance_through_unknown_space_with_compact_arms_and_body_skin'
        result=super().output(t,command,arm_mode,phase,belief)
        result['arm_targets']=compact_arms(t)
        result['phase']='settle_compact_arms' if t<5. else phase
        result['arm_extension']=0.
        result['navigation_information']='shared coarse map plus height-stratified local whole-body skin evidence'
        return result
