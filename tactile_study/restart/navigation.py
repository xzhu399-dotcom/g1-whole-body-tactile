"""Prior-map routes, deliberate hand probes and body-local contact recovery.

This module has no simulator dependency. It cannot read a root state, camera,
obstacle identity or evaluator outcome. Its inputs are the public nominal map,
estimated pose distribution, and permitted skin/IMU/encoder measurements.
"""
from __future__ import annotations
import heapq
import math
import numpy as np
from .controllers.qualification import arms_for_time


def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi


def rotate(v, yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s],[s,c]])@np.asarray(v)


class PriorRoute:
    """Small nominal-map A*; body clearance does not prevent deliberate hand touch."""
    def __init__(self, prior, clearance=.29):
        self.surfaces=prior['surfaces'];self.clearance=clearance;self.res=.10
        points=[np.asarray(o['pos'][:2]) for o in self.surfaces]
        points += [np.array(prior['prior_start_pose_xy_yaw'][:2]),np.array(prior['goal_region']['center_xy'])]
        self.lower=np.min(points,axis=0)-1.5;self.upper=np.max(points,axis=0)+1.5

    def free(self,p):
        for obj in self.surfaces:
            # Horizontal stair tops/low bars need a task-specific motion planner.
            if obj['pos'][2]+obj['size'][-1] < .45: continue
            if obj['pos'][2]-obj['size'][-1] > 1.45: continue
            q=obj.get('quat',[1,0,0,0]);yaw=2*math.atan2(q[3],q[0])
            relative=rotate(np.asarray(p)-obj['pos'][:2],-yaw)
            if obj['kind']=='box':
                distance=np.linalg.norm(np.maximum(np.abs(relative)-obj['size'][:2],0))
            else: distance=np.linalg.norm(relative)-obj['size'][0]
            if distance<self.clearance:return False
        return True

    def plan(self,start,goal):
        start,goal=np.asarray(start),np.asarray(goal)
        def key(p):return tuple(np.round((p-self.lower)/self.res).astype(int))
        def point(k):return self.lower+self.res*np.array(k)
        source,target=key(start),key(goal);queue=[(0.,source)];cost={source:0.};parent={}
        free_cache={}
        directions=[(a,b) for a in (-1,0,1) for b in (-1,0,1) if a or b]
        found=None
        while queue and len(cost)<15000:
            _,node=heapq.heappop(queue)
            if node==target or np.linalg.norm(point(node)-goal)<.12:found=node;break
            for dx,dy in directions:
                nxt=(node[0]+dx,node[1]+dy);p=point(nxt)
                if np.any(p<self.lower) or np.any(p>self.upper):continue
                if nxt not in free_cache:free_cache[nxt]=self.free(p)
                if not free_cache[nxt]:continue
                if dx and dy and (not self.free(point((node[0]+dx,node[1]))) or not self.free(point((node[0],node[1]+dy)))):continue
                value=cost[node]+math.hypot(dx,dy)*self.res
                if value<cost.get(nxt,float('inf')):
                    cost[nxt]=value;parent[nxt]=node
                    heapq.heappush(queue,(value+np.linalg.norm(p-goal),nxt))
        if found is None:return [],'no_nominal_route'
        nodes=[found]
        while nodes[-1]!=source:nodes.append(parent[nodes[-1]])
        route=[point(n).tolist() for n in nodes[::-1]]
        # Dense route retained to avoid smoothing a corner through a wall.
        return route+[goal.tolist()],'nominal_astar'


class TactileNavigator:
    """Development feedback strategy; efficiency is measured, not presumed optimal."""
    def __init__(self,prior,*,family_id,strategy='active_touch'):
        self.prior=prior;self.family_id=family_id;self.strategy=strategy
        self.router=PriorRoute(prior);self.goal=np.array(prior['goal_region']['center_xy'])
        self.mode='settle';self.phase_since=0.;self.route=[];self.route_index=0
        self.probe=None;self.probe_contacts=0;self.probe_done=strategy!='active_touch'
        self.last_touch=-100.;self.recovery_until=-1.;self.recovery_normal=np.zeros(2)
        self.arm_extension=1.;self.events=[];self.contact_recoveries=0
        self.last_progress_time=0.;self.last_progress_pose=None;self.stall_count=0
        self.last_plan_time=-100.;self.last_touch_fused=0;self.probe_count=0
        self.corner_route=[np.array(p) for p in prior.get('topology_hint',[])][1:]
        self.corner_index=0

    def _event(self,t,kind,**values):self.events.append({'time_s':float(t),'kind':kind,**values})

    def _probe_candidate(self,pose,cov):
        """Reachable finite plane candidates scored by distance and expected information.

        The one-dimensional covariance contraction is a local Gaussian heuristic,
        not a claim to reproduce TAPNAV's learned whole-body controller.
        """
        candidates=[]
        for obj in self.prior['surfaces']:
            if obj['kind']!='box' or obj['pos'][2]+obj['size'][2]<.7:continue
            q=obj.get('quat',[1,0,0,0]);yaw=2*math.atan2(q[3],q[0])
            center=np.array(obj['pos'][:2]);size=np.array(obj['size'][:2])
            local=rotate(pose[:2]-center,-yaw)
            for axis in (0,1):
                for sign in (-1,1):
                    n=np.zeros(2);n[axis]=sign
                    face=np.clip(local,-size,size);face[axis]=sign*size[axis]
                    normal=rotate(n,yaw);point=center+rotate(face,yaw)
                    if normal@(pose[:2]-point)<=0:continue
                    target=point+normal*.32
                    if not self.router.free(target):continue
                    distance=np.linalg.norm(target-pose[:2])
                    if distance>2.5:continue
                    information=.5*math.log1p(float(normal@cov[:2,:2]@normal)/(.035**2))
                    candidates.append((distance-.30*information,{'target':target.tolist(),'surface_point':point.tolist(),
                        'normal':normal.tolist(),'heading':math.atan2(-normal[1],-normal[0]),
                        'expected_information_nats':information}))
        for _,candidate in sorted(candidates,key=lambda item:item[0])[:3]:
            route,status=self.router.plan(pose[:2],candidate['target'])
            if route:return {**candidate,'route':route}
        return None

    def _follow(self,pose,target,speed=.18,final_heading=None):
        vector=np.asarray(target)-pose[:2];distance=np.linalg.norm(vector)
        if final_heading is not None and distance<.45:
            local=rotate(vector,-pose[2]);velocity=np.clip(.5*local,[-.10,-.07],[.12,.07])
            return np.r_[velocity,np.clip(1.5*wrap(final_heading-pose[2]),-.35,.35)]
        heading=math.atan2(vector[1],vector[0]) if distance>.10 else (pose[2] if final_heading is None else final_heading)
        error=wrap(heading-pose[2]);yaw=float(np.clip(1.5*error,-.42,.42))
        # Turn with both feet cycling before advancing into the uncertain route.
        forward=min(speed,.7*distance)*max(0.,math.cos(error)) if abs(error)<.65 else 0.
        return np.array([forward,0.,yaw])

    def update(self,time_s,belief,contacts,*,fused_contact_count=0):
        t=float(time_s);pose=np.array(belief['mean_xy_yaw']);cov=np.array(belief['covariance_se2'])
        contacts=[c for c in contacts if not c['is_support'] and c['force_n']>=1.]
        total_force=sum(c['force_n'] for c in contacts)
        arm_mode='left' if self.family_id=='W01' else 'forward'
        if t<5:
            return self._output(t,np.zeros(3),arm_mode,'settle_and_raise_hands',belief)
        if self.mode=='settle':
            self.mode='wall_follow' if self.family_id=='W01' else 'probe_select';self.phase_since=t
            self.last_progress_time=t;self.last_progress_pose=pose[:2].copy()
            self._event(t,'navigation_started',initial_belief=pose.tolist())
        if contacts:
            self.last_touch=t
            if self.family_id=='W01' and self.corner_index==0 and np.linalg.norm(pose[:2]-self.corner_route[0])<.45 and any(c['normal_base'][0]<-.5 for c in contacts):
                self.corner_index=1;self._event(t,'tactile_corner_confirmed_start_turn')
            if self.mode in ('probe_approach','probe_sense'):
                self.probe_contacts+=1
                if self.probe_contacts>=5 or fused_contact_count>self.last_touch_fused:
                    self.probe_done=True;self.mode='route';self.route=[]
                    self._event(t,'active_probe_contact_confirmed',parts=sorted({c['body_part'] for c in contacts}),
                                belief_after_touch=pose.tolist(),independent_contacts=fused_contact_count)
            normal=np.sum([np.array(c['normal_base'][:2])*min(c['force_n'],100.) for c in contacts],axis=0)
            norm=np.linalg.norm(normal)
            front=any(c['normal_base'][0]<-.45 and c['force_n']>12. for c in contacts)
            overloaded=total_force>110.
            if norm>0 and (front or overloaded) and t>self.recovery_until+.35:
                self.recovery_normal=normal/norm;self.recovery_until=t+.75;self.contact_recoveries+=1
                self._event(t,'touch_withdrawal',total_force_n=total_force,normal_body_xy=self.recovery_normal.tolist())
            self.arm_extension=max(.35,self.arm_extension-.04) if total_force>35. else min(1.,self.arm_extension+.01)
        else:self.arm_extension=min(1.,self.arm_extension+.005)
        if t<self.recovery_until:
            # Contact reaction points away from the surface, in the robot frame.
            return self._output(t,np.r_[self.recovery_normal*.10,0.],arm_mode,'contact_withdrawal',belief)
        if self.family_id=='W01':
            while self.corner_index<len(self.corner_route)-1 and np.linalg.norm(pose[:2]-self.corner_route[self.corner_index])<.25:
                self.corner_index+=1;self._event(t,'corner_turn',waypoint=self.corner_index)
            target=self.corner_route[min(self.corner_index,len(self.corner_route)-1)]
            final_heading=self.prior['goal_region'].get('heading_rad')
            cmd=self._follow(pose,target,.16,final_heading if self.corner_index==len(self.corner_route)-1 else None)
            # Seek the left wall with an active lateral hand sweep and bounded
            # body approach; losing touch around the bend causes reacquisition.
            if self.corner_index==0 and abs(cmd[2])<.15:
                cmd[1]=.025 if t-self.last_touch>1.2 else -.015 if total_force>55 else 0.
            if np.linalg.norm(pose[:2]-self.goal)<.08:
                cmd=np.array([0.,0.,np.clip(1.5*wrap(final_heading-pose[2]),-.35,.35)])
            return self._output(t,cmd,arm_mode,'wall_follow_and_corner_reacquire',belief)
        if self.mode=='probe_select':
            self.probe=self._probe_candidate(pose,cov) if not self.probe_done else None
            if self.probe:
                self.route=self.probe['route'];self.route_index=0;self.mode='probe_approach';self.phase_since=t;self.probe_count+=1
                self._event(t,'information_probe_selected',probe={k:v for k,v in self.probe.items() if k!='route'})
            else:self.mode='route'
        if self.mode=='probe_approach':
            distance=np.linalg.norm(pose[:2]-self.probe['target'])
            if distance<.32:self.mode='probe_sense';self.phase_since=t
        if self.mode=='probe_sense':
            error=wrap(self.probe['heading']-pose[2])
            cmd=np.array([.07 if abs(error)<.2 else 0.,0.,np.clip(1.5*error,-.35,.35)])
            if t-self.phase_since>7.:
                self.mode='route';self.probe_done=True;self.route=[];self._event(t,'probe_no_contact_timeout')
            return self._output(t,cmd,'forward','active_hand_probe',belief)
        if self.mode=='route' and (not self.route or t-self.last_plan_time>10.):
            self.route,status=self.router.plan(pose[:2],self.goal);self.route_index=0;self.last_plan_time=t
            self._event(t,'prior_map_replan',route_status=status)
        if not self.route:return self._output(t,np.zeros(3),arm_mode,'no_nominal_route',belief)
        while self.route_index<len(self.route)-1 and np.linalg.norm(pose[:2]-self.route[self.route_index])<.22:self.route_index+=1
        # Look ahead only along collision-checked adjacent route cells.
        target=self.route[self.route_index]
        cmd=self._follow(pose,target,.18)
        if np.linalg.norm(pose[:2]-self.last_progress_pose)>.15:
            self.last_progress_pose=pose[:2].copy();self.last_progress_time=t
        if t-self.last_progress_time>10.:
            self.stall_count+=1;self.last_progress_time=t;self.route=[]
            self.recovery_until=t+.8;self.recovery_normal=np.array([-.7,(-1)**self.stall_count*.7])
            self._event(t,'estimated_stall_recovery',count=self.stall_count)
        if self.mode=='route' and np.linalg.norm(pose[:2]-self.goal)<.12:cmd[:]=0.
        return self._output(t,cmd,arm_mode,self.mode,belief)

    def _output(self,t,command,arm_mode,phase,belief):
        return {'time_s':t,'command_body_velocity':np.asarray(command).tolist(),'height_m':.73,
                'arm_targets':arms_for_time(t,arm_mode,self.arm_extension),'phase':phase,
                'arm_extension':self.arm_extension,'route_index':self.route_index,'probe_count':self.probe_count,
                'contact_recoveries':self.contact_recoveries,'belief_mean_xy_yaw':belief['mean_xy_yaw'],
                'strategy':self.strategy,'runtime_world_pose_input':False,'camera_input':False}
