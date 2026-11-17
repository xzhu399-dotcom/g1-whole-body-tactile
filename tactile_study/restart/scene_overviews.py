"""Actual MuJoCo scene previews for the seven restarted task families.

These are static design images, not motion/contact evidence. The robot's raised
arms in walking previews are a named-joint planning pose, not a tested action.
"""
from __future__ import annotations
import argparse
import hashlib
import html
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ..realistic import _font
from ..occluded_scene import CAMERA_NAME,COVER_NAME
from .scenes import FAMILIES,build_scene,prior_map

WIDTH,HEIGHT = 1440,1070
INK,MUTED = "#1c3547","#506779"


def _sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _text(draw,text,xy,max_width,size=22,bold=False,color=INK):
    x,y=xy;font=_font(size,bold);line=""
    for word in text.split():
        candidate=(line+" "+word).strip()
        if line and draw.textlength(candidate,font=font)>max_width:
            draw.text((x,y),line,font=font,fill=color);y+=size+7;line=word
        else:line=candidate
    if line:draw.text((x,y),line,font=font,fill=color);y+=size+7
    return y


def _pose(model,data,family):
    if family.startswith("W"):
        for side,sign in (("left",1),("right",-1)):
            for joint,value in (("shoulder_pitch",-.85),("shoulder_roll",sign*.25),("elbow",.75)):
                item=model.joint(f"{side}_{joint}_joint")
                data.qpos[int(item.qposadr[0])]=value
        description="Static raised-hand planning pose; no controller or motion executed"
    else:
        description="Static upright scale reference before the passage; low-posture motion is required but not shown as executed"
    mujoco.mj_forward(model,data)
    return description


def _bounds(scene):
    points=[np.asarray(scene["start_pose"][:2]),np.asarray(scene["goal"]["center_xy"])]
    for o in scene["obstacles"]:
        extent=float(np.linalg.norm(o["size"])) if o["kind"]=="box" else max(o["size"])
        points.extend((np.asarray(o["pos"][:2])-extent,np.asarray(o["pos"][:2])+extent))
    return np.min(points,axis=0),np.max(points,axis=0)


def _observer(model,data,scene,width=950,height=590):
    lo,hi=_bounds(scene)
    camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:]=[*(lo+hi)/2,.70]
    camera.distance=max(4.0,float(max(hi-lo))*1.10)
    camera.azimuth,camera.elevation=225,-32
    option=mujoco.MjvOption();option.geomgroup[:]=1;option.geomgroup[3]=0
    cutaway=[]
    with mujoco.Renderer(model,height=height,width=width) as renderer:
        renderer.update_scene(data,camera=camera,scene_option=option)
        for g in renderer.scene.geoms[:renderer.scene.ngeom]:
            if g.objtype!=mujoco.mjtObj.mjOBJ_GEOM or g.objid<0:continue
            name=model.geom(g.objid).name
            if name.startswith("scene__") and any(token in name for token in ("room_","corridor_","wall_before","wall_after","vehicle_cabin","vehicle_hood","vehicle_rear_body","vehicle_underbody")):
                g.rgba[3]=.24 if "vehicle" in name else .20;g.transparent=1;cutaway.append(name)
            if "scene__support__stair_" in name:
                g.rgba[:]=[.28,.48,.62,1];g.matid=-1
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
        # Display-only target disks, never model/sensor geometry.
        for xy,color in ((scene["start_pose"][:2],[.1,.5,.7,.8]),(scene["goal"]["center_xy"],[.15,.7,.35,.85])):
            if renderer.scene.ngeom>=renderer.scene.maxgeom:break
            geom=renderer.scene.geoms[renderer.scene.ngeom]
            mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_ELLIPSOID,np.array([.16,.16,.005]),np.array([*xy,.008]),np.eye(3).ravel(),np.asarray(color,dtype=np.float32))
            renderer.scene.ngeom+=1
        rgb=renderer.render().copy()
    return Image.fromarray(rgb),cutaway


def _prior_plan(prior,width=438,height=590):
    panel=Image.new("RGB",(width,height),"#eef3f6");draw=ImageDraw.Draw(panel)
    _text(draw,"NOMINAL PRIOR MAP",(17,12),width-30,20,True)
    _text(draw,"Available before motion. Live pose must be estimated from proprioception and touch.",(17,43),width-30,15,color=MUTED)
    surfaces=prior["surfaces"]
    points=[np.asarray(prior["prior_start_pose_xy_yaw"][:2]),np.asarray(prior["goal_region"]["center_xy"])]
    polygons=[]
    for o in surfaces:
        if "lintel" in o["name"] or "vehicle_cabin" in o["name"] or "vehicle_hood" in o["name"] or "vehicle_rear_body" in o["name"] or "windshield" in o["name"]:continue
        center=np.asarray(o["pos"][:2]);q=o.get("quat",[1,0,0,0]);angle=2*math.atan2(q[3],q[0])
        if o["kind"]=="box":
            xy=np.asarray([[-1,-1],[-1,1],[1,1],[1,-1]])*o["size"][:2]
            rot=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
            polygon=xy@rot.T+center;polygons.append((o,polygon));points.extend(polygon)
        else:
            radius,halfheight=o["size"][:2]
            # Wheel cylinders have horizontal axes; project their actual orientation.
            from scipy.spatial import ConvexHull
            rotation=np.zeros(9);mujoco.mju_quat2Mat(rotation,np.asarray(q,dtype=float));rotation=rotation.reshape(3,3)
            points3=np.asarray([[radius*math.cos(a),radius*math.sin(a),z] for z in (-halfheight,halfheight) for a in np.linspace(0,2*math.pi,32,endpoint=False)])
            projected=(points3@rotation.T)[:,:2]+center
            polygon=projected[ConvexHull(projected).vertices]
            polygons.append((o,polygon));points.extend(polygon)
    lo,hi=np.min(points,axis=0)-.3,np.max(points,axis=0)+.3
    scale=min((width-42)/(hi[0]-lo[0]),(height-190)/(hi[1]-lo[1]))
    plot_center=np.array([width/2,(height+100)/2]);world_center=(lo+hi)/2
    def px(xy):
        delta=(np.asarray(xy)-world_center)*scale
        return tuple(plot_center+np.array([delta[0],-delta[1]]))
    for o,poly in polygons:
        color="#829ba9" if o.get("map_role")=="support" else "#c7895d"
        if any(word in o["name"] for word in ("room_","corridor_","wall_")):color="#a6b5bd"
        draw.polygon([px(x) for x in poly],fill=color,outline="#4f6570")
    hint=prior["topology_hint"]
    if len(hint)>1:
        draw.line([px(p) for p in hint],fill="#286c89",width=3)
    for xy,color,label in ((prior["prior_start_pose_xy_yaw"][:2],"#197ca2","S"),(prior["goal_region"]["center_xy"],"#31834c","G")):
        x,y=px(xy);draw.ellipse((x-9,y-9,x+9,y+9),fill=color);draw.text((x+10,y-10),label,font=_font(17,True),fill=color)
    _text(draw,"S: prior start mean   G: goal region",(17,height-60),width-30,15)
    _text(draw,"Line: coarse topology hint, not an executed path",(17,height-36),width-30,14,color=MUTED)
    return panel


def render_preview(family_id,variant,output):
    model,data,scene=build_scene(family_id,variant);prior=prior_map(family_id,variant)
    pose=_pose(model,data,family_id)
    picture,cutaway=_observer(model,data,scene)
    cover_id=model.geom(COVER_NAME).id
    with mujoco.Renderer(model,height=120,width=160) as camera:
        camera.update_scene(data,camera=CAMERA_NAME);rgb=camera.render().copy()
        camera.enable_segmentation_rendering();seg=camera.render().copy()
    cover_pixels=int(np.count_nonzero((seg[:,:,0]==cover_id)&(seg[:,:,1]==mujoco.mjtObj.mjOBJ_GEOM)))
    if cover_pixels!=120*160:raise RuntimeError(f"Static camera preview not fully covered: {scene['scene_id']}")
    image=Image.new("RGB",(WIDTH,HEIGHT),"#f6f8fa");draw=ImageDraw.Draw(image)
    family=next(f for f in FAMILIES if f["id"]==family_id)
    draw.rectangle((0,0,WIDTH,31),fill="#183849")
    draw.text((23,6),"NEW STUDY | STATIC SCENE DESIGN | NO EXECUTED MOTION OR CONTACT MEASUREMENT",font=_font(17,True),fill="white")
    _text(draw,f"{scene['scene_id']} | {family['name']}",(24,48),WIDTH-48,31,True)
    _text(draw,scene["varied_feature"],(25,91),WIDTH-50,19,color=MUTED)
    image.paste(picture,(22,137));image.paste(_prior_plan(prior),(980,137))
    inset=Image.fromarray(rgb).resize((176,132));image.paste(inset,(36,574))
    draw.rectangle((36,553,212,574),fill="#183849");draw.text((41,555),"COVERED HEAD CAMERA",font=_font(11,True),fill="white")
    y=_text(draw,"Required action: "+family["motion"],(25,750),WIDTH-50,22,True)
    y=_text(draw,"How touch is used: "+family["touch"],(25,y+9),WIDTH-50,20)
    y=_text(draw,"Controller needed: "+family["controller_requirement"],(25,y+9),WIDTH-50,18,color=MUTED)
    _text(draw,pose+". Translucent structures are observer cutaways; their colliders remain present.",(25,1015),WIDTH-50,16,color=MUTED)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError(output)
    image.save(output)
    return {"scene_id":scene["scene_id"],"family_id":family_id,"variant":variant,"image":output.name,
            "image_sha256":_sha(output),"static_pose":pose,"executed_motion":False,
            "covered_camera_pixels":cover_pixels,"camera_total_pixels":120*160,
            "observer_cutaway_only":cutaway,"scene_truth":scene,"public_prior_map":prior}


def generate(root):
    root=Path(root);output=root/"scene_overviews";output.mkdir(parents=True,exist_ok=True)
    manifest={"schema":"g1_restarted_static_scene_gallery_v1","executed_motion":False,"images":[],"family_overviews":{},
              "source_sha256":{name:_sha(Path(__file__).with_name(name)) for name in ("scenes.py","scene_overviews.py")}}
    family_cards=[]
    for family in FAMILIES:
        fid=family["id"];entries=[]
        for variant in range(1,11):
            entry=render_preview(fid,variant,output/f"{fid}-V{variant:02d}.png")
            entries.append(entry);manifest["images"].append(entry)
        sheet=Image.new("RGB",(1800,2290),"#e9eff3");draw=ImageDraw.Draw(sheet)
        draw.text((24,12),f"{fid} | {family['name']} | ten proposed variants",font=_font(29,True),fill=INK)
        draw.text((24,53),"Actual static MuJoCo scene renders; no task execution or sensor results are implied.",font=_font(20),fill=MUTED)
        for index,entry in enumerate(entries):
            with Image.open(output/entry["image"]) as source:
                # Keep the entire rendered scene and its prior-map panel.
                thumb=source.crop((0,35,1440,727)).resize((880,423))
            sheet.paste(thumb,(15+(index%2)*895,100+(index//2)*435))
        filename=f"{fid}_ten_variants.png";sheet.save(output/filename)
        manifest["family_overviews"][fid]={"image":filename,"sha256":_sha(output/filename),"representative":entries[0]["image"]}
        family_cards.append(f'<section><h2>{fid}: {html.escape(family["name"])}</h2><p>{html.escape(family["motion"])}</p><a href="{entries[0]["image"]}"><img src="{entries[0]["image"]}"></a><p><a href="{filename}">All ten variants</a></p></section>')
        print(json.dumps({"family":fid,"static_scene_images":10,"executed_trials":0}),flush=True)
    overview=Image.new("RGB",(2240,2320),"#e9eff3");draw=ImageDraw.Draw(overview)
    draw.text((25,15),"Seven tactile-navigation scene families",font=_font(40,True),fill=INK)
    draw.text((25,69),"Walking: W01-W04 | Crawling and low posture: C01-C03 | Static designs, not execution evidence",font=_font(23),fill=MUTED)
    for index,family in enumerate(FAMILIES):
        with Image.open(output/f"{family['id']}-V01.png") as source:
            tile=source.crop((0,35,1440,727)).resize((1100,529))
        overview.paste(tile,(15+(index%2)*1110,130+(index//2)*543))
    overview.save(output/"scene_families_overview.png")
    manifest["overview"]={"image":"scene_families_overview.png","sha256":_sha(output/"scene_families_overview.png")}
    page='<!doctype html><html lang="en"><meta charset="utf-8"><title>New tactile scene families</title><style>body{max-width:1480px;margin:30px auto;padding:0 20px;font:17px/1.5 system-ui;background:#edf3f6;color:#19394b}section{background:white;padding:20px;margin:22px 0}img{width:100%}</style><h1>Seven new scene families</h1><p>These images show constructed physics geometry and explicitly static planning poses. The robot has a nominal prior map; runtime global pose and camera observations are withheld from navigation. Videos and contact heatmaps require separately audited dynamic trials.</p>'+''.join(family_cards)+'</html>'
    (output/"index.html").write_text(page,encoding="utf-8")
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,default=Path("study/tactile_navigation_restart"))
    args=parser.parse_args();manifest=generate(args.root);print(json.dumps({"scene_images":len(manifest["images"]),"families":len(manifest["family_overviews"])}))


if __name__=="__main__":main()
