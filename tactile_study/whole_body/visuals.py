"""Actual G1 part meshes with measured contact heat, including chest and back."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ..realistic import _font
from ..restart.reporting import PARTS, LABELS, collision_inventory
from ..uncertain_map.reporting import write, sha

PART_VIEWS = ('head', 'chest', 'back', 'torso', 'pelvis', 'shoulder', 'upper_arm', 'forearm',
              'wrist', 'hand', 'hip', 'thigh', 'shin', 'ankle', 'foot', 'torso_sides')
SUPPORT_VIEWS = ('forearm','wrist','hand','ankle','foot')
TITLES = dict(LABELS, chest='Chest / anterior torso', back='Back / posterior torso',
              torso_sides='Torso sides / top / bottom / edges', torso='Whole torso')
SIDES = {'head', 'chest', 'back', 'torso', 'torso_sides', 'pelvis'}
PALETTE = matplotlib.colormaps['YlOrRd']


def _selected_rows(group, part, role='environment'):
    if part in ('chest', 'back'):
        return [r for r in group['region_cells'] if r['anatomical_region'] == part and r['role'] == role]
    if part == 'torso_sides':
        return [r for r in group['region_cells'] if r['anatomical_region'].startswith('torso_') and r['role'] == role]
    return [r for r in group['cells'] if r['body_part'] == part and r['role'] == role]


def _neutral(group):
    model = mujoco.MjModel.from_binary_path(str(Path(group['source_runs'][0])/'model.mjb'))
    data = mujoco.MjData(model)
    if model.nkey: mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[:2] = 0.; data.qpos[3:7] = [1., 0., 0., 0.]
    for side, sign in (('left', 1), ('right', -1)):
        for name, value in (('shoulder_pitch', -.35), ('shoulder_roll', sign*.3), ('elbow', .6)):
            data.qpos[int(model.joint(f'{side}_{name}_joint').qposadr[0])] = value
    mujoco.mj_forward(model, data)
    model.vis.map.znear=.0001
    model.vis.global_.ipd=0.
    return model, data


def _fit_part_camera(renderer,model,data,points,camera):
    """Fit small parts without the whole-robot camera's 0.65m distance floor."""
    renderer.update_scene(data,camera=camera)
    gl=renderer.scene.camera[0]
    forward,up=np.asarray(gl.forward),np.asarray(gl.up);right=np.cross(forward,up)
    relative=points-np.asarray(camera.lookat);x,y,z=relative@right,relative@up,relative@forward
    tangent=math.tan(math.radians(float(model.vis.global_.fovy))/2)
    camera.distance=max(.06,float(np.max(np.maximum(abs(x)/(tangent*.75)-z,abs(y)/(tangent*.75)-z))))
    depth=camera.distance+z
    ratio=max(float(np.max(abs(x)/(depth*tangent))),float(np.max(abs(y)/(depth*tangent))))
    if depth.min()<=0 or ratio>.75001:raise ValueError('Body-part camera failed fit check')
    return camera,{'maximum_normalized_extent':ratio,'minimum_depth_m':float(depth.min()),'fit_point_count':len(points)}


def _picture(renderer, model, data, rows, geometry, direction, maximum):
    """View from an explicit anatomical/world-neutral direction, not guessed labels."""
    direction = np.asarray(direction, dtype=float); direction /= np.linalg.norm(direction)
    points = []; corners = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    for gid in sorted(geometry):
        local = model.geom_aabb[gid,:3]+corners*model.geom_aabb[gid,3:]
        points.append(local@data.geom_xmat[gid].reshape(3,3).T+data.geom_xpos[gid])
    if not points: raise ValueError('No visual geometry for part')
    for row in rows:
        bid=model.body(row['body_name']).id
        point=data.xpos[bid]+data.xmat[bid].reshape(3,3)@np.asarray(row['point_body_local_m'])
        points.append(point+corners*.007)
    points = np.vstack(points)
    camera = mujoco.MjvCamera(); camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = float(np.degrees(np.arctan2(direction[1], direction[0])))
    camera.elevation = float(np.degrees(np.arcsin(direction[2])))
    camera.lookat[:] = (points.min(axis=0)+points.max(axis=0))/2
    camera.distance = 2.
    options = mujoco.MjvOption(); options.geomgroup[:] = 0; options.geomgroup[2] = 1
    renderer.update_scene(data, camera=camera, scene_option=options)
    # MuJoCo's free-camera azimuth is a viewing direction. Verify the camera
    # side from its actual GL position and invert the angles if necessary.
    actual = np.asarray(renderer.scene.camera[0].pos)-camera.lookat
    if np.dot(actual, direction) < 0:
        camera.azimuth += 180.; camera.elevation *= -1.
    camera, fit = _fit_part_camera(renderer,model,data,points,camera)
    renderer.update_scene(data, camera=camera, scene_option=options)
    scene = renderer.scene
    actual = np.asarray(scene.camera[0].pos)-camera.lookat
    if np.dot(actual/np.linalg.norm(actual), direction) < .95:
        raise ValueError('Part view is not on its declared anatomical side')
    for geom in scene.geoms[:scene.ngeom]:
        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid not in geometry:
            geom.rgba[3] = 0.; geom.transparent = 1
        else:
            geom.rgba[:] = [.6,.64,.68,1.]; geom.matid = -1; geom.specular = .1
    scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    forward, up = np.asarray(scene.camera[0].forward), np.asarray(scene.camera[0].up)
    right = np.cross(forward, up)
    backdrop = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(backdrop, mujoco.mjtGeom.mjGEOM_BOX, np.array([5.,5.,.001]),
        camera.lookat+1.5*forward, np.column_stack((right,up,-forward)).ravel(), np.array([.90,.93,.95,1.],dtype=np.float32))
    backdrop.emission=.35; scene.ngeom+=1
    for row in rows:
        bid=model.body(row['body_name']).id
        point=data.xpos[bid]+data.xmat[bid].reshape(3,3)@np.asarray(row['point_body_local_m'])
        geom=scene.geoms[scene.ngeom]
        color=np.asarray(PALETTE(min(1.,row['sampled_time_percent']/max(maximum,1e-12))),dtype=np.float32)
        mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([.007]*3),point,np.eye(3).ravel(),color)
        geom.emission=.5;scene.ngeom+=1
    return Image.fromarray(renderer.render().copy()), fit


def _legend(draw, x, y, width, maximum, *, text='Occupied time per 10 mm coordinate bin'):
    draw.text((x,y),text,font=_font(18,True),fill='#334f61')
    for pixel in range(width):
        draw.line((x+pixel,y+29,x+pixel,y+49),fill=tuple(int(255*c) for c in PALETTE(pixel/max(1,width-1))[:3]))
    draw.text((x,y+55),'0%',font=_font(17),fill='#334f61')
    draw.text((x+width//2-35,y+55),f'{maximum/2:.4f}%',font=_font(17),fill='#334f61')
    draw.text((x+width-100,y+55),f'{maximum:.4f}%',font=_font(17),fill='#334f61')


def surface_figures(group, root, label):
    """Cache by measured cells/model/renderer, independently of report timestamps."""
    root=Path(root); family=group['family_id']
    payload={'renderer':sha(__file__),'group':group,'label':label}
    key=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:16]
    folder=root/'body_surface_heatmaps'/family/('surface_'+key)
    manifest=folder/'manifest.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text(encoding='utf-8'))
        if all((folder/name).is_file() and sha(folder/name)==digest for name,digest in saved['images'].items()): return folder
        raise ValueError('Immutable body-map cache changed: '+str(folder))
    folder.mkdir(parents=True,exist_ok=False)
    if not group['attempts']:
        blank=Image.new('RGB',(1300,400),'#edf2f5');draw=ImageDraw.Draw(blank)
        draw.text((30,35),family+' | NO CURRENT EXECUTED DATA',font=_font(32,True),fill='#344f60')
        draw.text((30,110),'No contact rate or body surface can be ranked from this revision.',font=_font(23),fill='#536775')
        for name in ('body_surface_contact_heatmap.png','specific_body_parts_heatmap.png',*[f'part_{p}.png' for p in PART_VIEWS],*[f'part_{p}_floor_stance.png' for p in SUPPORT_VIEWS]): blank.save(folder/name)
    else:
        model,data=_neutral(group);inventory=collision_inventory(model)
        visual={r['geom_id'] for r in inventory if not r['collision_enabled']}
        title='FAILED ATTEMPTS ONLY' if group.get('successes')==0 else 'All attempts, including failures'
        if 'DEVELOPMENT' in label:title='EXCLUDED DEVELOPMENT / '+title
        state=f"{group['attempts']} trials | {group.get('successes',0)} goals | {group['duration_s']:.2f} robot-seconds"
        image=Image.new('RGB',(1480,1030),'#f4f7f9');draw=ImageDraw.Draw(image)
        draw.text((20,18),family+' | Whole-body contact heat | '+title,font=_font(29,True),fill='#203b4d')
        draw.text((20,60),state,font=_font(20),fill='#6d5150')
        qa=[]
        with mujoco.Renderer(model,height=350,width=350,max_geom=25000) as renderer:
            for col,(contact_role,name) in enumerate((('environment','Task / body contact'),('support','Ordinary flat-floor stance'))):
                rows=[r for r in group['cells'] if r['role']==contact_role]
                maximum=max((r['sampled_time_percent'] for r in rows),default=0.)
                draw.text((20+col*735,102),name,font=_font(23,True),fill='#244458')
                for j,direction in enumerate(((1,-.4,.1),(-1,.4,.1))):
                    pic,fit=_picture(renderer,model,data,rows,visual,direction,maximum);qa.append(fit)
                    image.paste(pic,(15+col*735+j*350,140))
                _legend(draw,20+col*735,520,690,maximum)
            notes=['Task contact includes raised supports / obstacle braces and broad-body floor contact.',
                   'Ordinary floor stance is separated; original logger support classifications remain in the CSVs.',
                   'Color shows observed local-cell occupancy, not information value or collision reward.',
                   'Each cell is counted once per recorded sample; failures and zero-contact trials remain included.',
                   'The neutral body display is an atlas, not a reconstructed task pose. Both sides are retained.',
                   '10 mm 3D bins are not equal-area physical patches; 7 mm markers are display footprints.',
                   'Contact is on collision proxies; a visual-mesh overlay cannot establish exact physical shell placement.',
                   'A real shoulder-cap mounting decision needs shell CAD, sensor dimensions and allowable areas.']
            for i,line in enumerate(notes):draw.text((20,640+42*i),line,font=_font(20),fill='#4b6170')
            image.save(folder/'body_surface_contact_heatmap.png')
            atlas=Image.new('RGB',(2000,1900),'#f4f7f9');adraw=ImageDraw.Draw(atlas)
            adraw.text((20,16),family+' | Body-part task-contact maps | '+title,font=_font(28,True),fill='#203b4d')
            adraw.text((20,55),'Same within-part scale for both sides. Open each part image for full-size views and coordinates.',font=_font(18),fill='#4e6472')
            views=[(part,'environment',f'part_{part}.png') for part in PART_VIEWS]+[(part,'support',f'part_{part}_floor_stance.png') for part in SUPPORT_VIEWS]
            for number,(part,contact_role,filename) in enumerate(views):
                rows=_selected_rows(group,part,contact_role)
                maximum=max((r['sampled_time_percent'] for r in rows),default=0.)
                central=part in SIDES
                canvas=Image.new('RGB',(1100,650 if central else 1050),'#f4f7f9');painter=ImageDraw.Draw(canvas)
                scope='task contact' if contact_role=='environment' else 'ordinary floor stance'
                painter.text((20,16),family+' | '+TITLES[part]+' | '+scope,font=_font(28,True),fill='#203b4d')
                painter.text((20,57),state+' | '+title,font=_font(18),fill='#6d5150')
                sides=('none',) if part in SIDES else ('left','right')
                parent='torso' if part in ('chest','back','torso_sides') else part
                directions=((1,-.3,.12),(-1,.3,.12),(0,-1,.12))
                viewnames=('Anterior / front','Posterior / rear','Lateral / side')
                if part=='foot':directions=((1,-.3,.2),(-1,.3,.2),(0,-.1,-1));viewnames=('Toe / front','Heel / rear','SOLE / underside')
                for row_i,side in enumerate(sides):
                    subset=[r for r in rows if r['side']==side]
                    gids={r['geom_id'] for r in inventory if r['body_part']==parent and r['side']==side and not r['collision_enabled']}
                    y=105+row_i*410
                    painter.text((20,y-24),'Central part' if side=='none' else side.upper(),font=_font(19,True),fill='#294b5d')
                    side_directions=list(directions)
                    if side=='left' and part!='foot':side_directions[2]=(0,1,.12)
                    for j,(direction,viewname) in enumerate(zip(side_directions,viewnames)):
                        pic,fit=_picture(renderer,model,data,subset,gids,direction,maximum);qa.append(fit)
                        canvas.paste(pic,(15+j*360,y));painter.text((22+j*360,y+350),viewname,font=_font(16),fill='#4b6170')
                _legend(painter,20,510 if central else 890,1040,maximum,text=scope.capitalize()+': each local 10 mm bin / all recorded robot-time')
                painter.text((20,604 if central else 984),'Gray: no observed contact in this panel. Both sides share this scale; panels use independent scales.',font=_font(16),fill='#4b6170')
                canvas.save(folder/filename)
                if contact_role=='environment':
                    thumb=canvas.copy();thumb.thumbnail((480,440),Image.Resampling.LANCZOS)
                    atlas.paste(thumb,(10+(number%4)*495,90+(number//4)*450+(440-thumb.height)//2))
            atlas.save(folder/'specific_body_parts_heatmap.png')
        write(folder/'render_qa.json',{'all_views_passed':all(q['maximum_normalized_extent']<=.75001 for q in qa),'views':len(qa),
              'anatomical_camera_side_verified':True,'source_model':str(Path(group['source_runs'][0])/'model.mjb')})
    write(folder/'surface_cells.json',{'family_id':family,'cell_pitch_m':.01,'attempts':group['attempts'],
          'duration_s':group['duration_s'],'cells':group['cells'],'region_cells':group.get('region_cells',[]),
          'definition':'Observed 3D coordinate bins, not equal-area physical patches or optimized tactile placement.'})
    write(manifest,{'key':key,'renderer_sha256':sha(__file__),'label':label,'images':{p.name:sha(p) for p in folder.glob('*.png')}})
    return folder
