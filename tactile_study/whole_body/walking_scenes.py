"""Plausible distributed-contact fixtures; exact placements stay evaluator-only."""
import math
import xml.etree.ElementTree as ET
import mujoco
from ..uncertain_map.walking_scenes import walking_specification as old_spec, build_walking_tree as old_tree
from ..restart.scenes import camera_metadata, COVER_NAME

GEOMETRY_REVISION = 'whole_body_walking_padded_projections_v02'


def box(name,pos,size):
    return {'name':name,'kind':'box','pos':list(pos),'size':list(size),
            'rgba':[.30,.55,.62,1.], 'role':'obstacle', 'material':'padded research fixture',
            'solref':[.04,1.], 'friction':[.45,.005,.0001]}


def specification(family,variant):
    truth=old_spec(family,variant)
    i=variant-1
    additions=[]
    if family=='W01':
        corner=truth['corner']['point_xy']; x,y=corner
        turn=1 if truth['corner']['bend_direction']=='left' else -1
        first=truth['obstacles'][0]; second=truth['obstacles'][1]
        z=.96+.035*(i%4)
        near=first['pos'][0]-first['size'][0]+.12
        far=x-.07
        additions.append(box('body_bumper_before_corner',[(near+far)/2,y-.15,z],[(far-near)/2,.035,.095]))
        end=y+turn*truth['corner']['segment_length_after_m']
        a,b=sorted((y+turn*.07,end-turn*.10))
        # Bumper projects toward the robot-side route, but remains separate from the wall solid.
        additions.append(box('body_bumper_after_corner',[x+turn*.15,(a+b)/2,z],[.035,(b-a)/2,.095]))
        truth['varied_feature']+='; separated upper-body bumper z='+str(round(z,3))
    elif family=='W02':
        for obstacle in truth['obstacles']:
            if obstacle['name']=='room_side_1':
                x,y,_=obstacle['pos']; half=obstacle['size'][0]
                additions.append(box('side_wall_body_bumper',[x,y-.18,.99+.03*(i%3)],[max(.1,half-.16),.035,.10]))
            elif obstacle['name'].startswith('exit_') and obstacle['name'].endswith('_jamb'):
                x,y,_=obstacle['pos']; sy=obstacle['size'][1]
                # Projecting upper lintel-side/jamb padding leaves the floor route unchanged.
                additions.append(box(obstacle['name']+'_shoulder_panel',[x-.15,y,.875+.015*(i%4)],[.035,max(.03,sy-.025),.075]))
        truth['varied_feature']+='; upper-body bumper and projecting entrance panels'
    else:
        cabinet=next(o for o in truth['obstacles'] if o['name']=='cabinet')
        x,y,_=cabinet['pos']; sx,sy,_=cabinet['size']
        additions.append(box('projecting_chest_shelf',[x-sx-.13,y,.94+.025*(i%4)],[.14,sy+.06,.085]))
        # Different furniture exposes a low ledge to the thigh while feet pass below it.
        targets=[o for o in truth['obstacles'] if o['name'] not in ('cabinet',) and 'room_' not in o['name']]
        if targets:
            o=targets[-1]; x,y,_=o['pos']
            additions.append(box('projecting_thigh_ledge',[x-.18,y,.40+.012*(i%4)],[.15,.24,.045]))
        truth['varied_feature']+='; upper shelf and knee/thigh-height ledge'
    truth['obstacles'] += additions
    truth.update(geometry_revision=GEOMETRY_REVISION, physics_revision=11,
        required_motion='Learned walking with compact arms, bounded shoulder-side/yaw probes, contact-normal release and route change',
        tactile_decision='Use any observed body-region cue to acquire a local boundary; compare whole skin with distal skin only',
        construction_status='compiled_static_scene_not_executed',
        whole_body_fixture_scope='Rigid padded research fixtures with declared solver compliance. No extra mass, root wrench, contact quota, or concealed navigation geometry.')
    return truth, additions


def build_walking_tree(family,variant):
    tree=old_tree(family,variant)
    truth,additions=specification(family,variant)
    world=tree.find('worldbody')
    for o in additions:
        ET.SubElement(world,'geom',name='scene__obstacle__'+o['name'], type='box',
            pos=' '.join(map(str,o['pos'])),size=' '.join(map(str,o['size'])),
            rgba=' '.join(map(str,o['rgba'])),contype='8',conaffinity='5',
            solref='.04 1',solimp='.8 .95 .01',friction='.45 .005 .0001')
    tree.set('model',f'whole_body_{family}_V{variant:02d}')
    return tree


def build_walking_scene(family,variant):
    truth,_=specification(family,variant)
    model=mujoco.MjModel.from_xml_string(ET.tostring(build_walking_tree(family,variant),encoding='unicode'))
    data=mujoco.MjData(model);mujoco.mj_resetDataKeyframe(model,data,0)
    data.qpos[:7]=model.qpos0[:7];data.qpos[:2]=truth['start_pose'][:2]
    yaw=truth['start_pose'][2];data.qpos[3:7]=[math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
    mujoco.mj_forward(model,data)
    truth['obstacle_geom_ids']=[model.geom('scene__'+o['role']+'__'+o['name']).id for o in truth['obstacles']]
    truth['camera']=camera_metadata(model,data)
    truth['cover']={'name':COVER_NAME,'geom_id':model.geom(COVER_NAME).id,'collision_masks':[0,0],'adds_mass':False}
    return model,data,truth
