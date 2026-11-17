"""Side-by-side executed scene geometry and the actual shared public prior."""
from __future__ import annotations

import html
import json
import math
import os
import shutil
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ..realistic import _font
from ..restart.scene_overviews import _text
from ..restart.media import sha, _fit_body_camera
from ..restart.reporting import read_json, write_json
from .analysis import FAMILIES
from ..uncertain_map.coarse_prior import prior_sha256

_RENDERER_SOURCE_SHA256 = sha(Path(__file__))
CAMERA_REVISION = 3


def _marker_specs(scene):
    return [(np.array([*scene['start_pose'][:2], .008]), [.1, .5, .7, .8]),
            (np.array([*scene['goal']['center_xy'], float(scene['goal'].get('support_height_m', 0.))+.008]),
             [.15, .7, .35, .85])]


def _observer_fitted(model, data, scene, width, height):
    """Fit actual visible geometry AND full display-only start/goal disks."""
    corners = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
    points = []
    for gid in np.flatnonzero((model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE) & (model.geom_group != 3)):
        center, half = model.geom_aabb[gid, :3], model.geom_aabb[gid, 3:]
        points.append((center+corners*half)@data.geom_xmat[gid].reshape(3, 3).T+data.geom_xpos[gid])
    markers = _marker_specs(scene)
    for position, _ in markers:
        points.append(position+corners*np.array([.16, .16, .005]))
    camera = mujoco.MjvCamera(); camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation = 225, -32
    options = mujoco.MjvOption(); options.geomgroup[:] = 1; options.geomgroup[3] = 0
    cutaway = []
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        camera, fit = _fit_body_camera(renderer, model, data, np.vstack(points), camera, width, height)
        renderer.update_scene(data, camera=camera, scene_option=options)
        for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
            if geom.objtype != mujoco.mjtObj.mjOBJ_GEOM or geom.objid < 0: continue
            name = model.geom(geom.objid).name
            if name.startswith('scene__') and any(token in name for token in ('room_', 'corridor_', 'wall_before', 'wall_after', 'vehicle_cabin', 'vehicle_hood', 'vehicle_rear_body', 'vehicle_underbody')):
                geom.rgba[3] = .24 if 'vehicle' in name else .20
                geom.transparent = 1; cutaway.append(name)
            if 'scene__support__stair_' in name:
                geom.rgba[:] = [.28, .48, .62, 1]; geom.matid = -1
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        for position, color in markers:
            geom = renderer.scene.geoms[renderer.scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ELLIPSOID, np.array([.16, .16, .005]),
                               position, np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
            renderer.scene.ngeom += 1
        picture = Image.fromarray(renderer.render().copy())
    return picture, cutaway, dict(fit, includes_complete_start_and_goal_disks=True,
                                 goal_marker_height_m=float(markers[1][0][2]))


def _rectangle(painter, px, x_range, y_range, fill, *, label=None):
    x0, y1 = px([x_range[0], y_range[0]])
    x1, y0 = px([x_range[1], y_range[1]])
    bounds = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    painter.rectangle(bounds, fill=fill, outline='#8398a6', width=2)
    if label:
        painter.text((bounds[0]+5, bounds[1]+4), label, fill='#304b5e', font=_font(13))


def prior_picture(prior, *, width=660, height=650):
    picture = Image.new('RGB', (width, height), '#eef4f7'); draw = ImageDraw.Draw(picture)
    _text(draw, 'WHAT THE ROBOT KNOWS BEFORE MOVING', (20, 14), width-40, 22, True)
    _text(draw, 'Same public prior for every hidden variant; no exact path or live view.', (20, 52), width-40, 17)
    _text(draw, f"Nominal map scale {prior.get('map_xy_resolution_m','?')} m; structural uncertainty {prior.get('map_position_std_m','?')} m.", (20, 102), width-40, 16)
    xspan = (-1., max(4., float(prior['goal_region']['center_xy'][0])+max(1., prior['goal_region'].get('radius_m', 0.))+.1))
    yspan = (-2.5, 2.5)
    def px(point):
        return (35+(point[0]-xspan[0])/(xspan[1]-xspan[0])*(width-70),
                155+(yspan[1]-point[1])/(yspan[1]-yspan[0])*310)
    # Anchors are deliberately drawn with an uncertainty halo, never as known obstacles.
    sigma = float(prior.get('map_position_std_m', 0.))
    for surface in prior.get('surfaces', []):
        center, size = surface['pos'], surface['size']
        _rectangle(draw, px, [center[0]-size[0]-sigma, center[0]+size[0]+sigma],
                   [center[1]-size[1]-sigma, center[1]+size[1]+sigma], '#d8e4ed')
        a = px([center[0]-size[0], center[1]-size[1]])
        b = px([center[0]+size[0], center[1]+size[1]])
        draw.rectangle((min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])), outline='#728ba0', width=2)
    family = prior['family_id']
    if family == 'W01':
        uncertainty = prior['wall_uncertainty']
        _rectangle(draw, px, uncertainty['corner_x_range_m'], [-2., 2.4], '#f5e5bb', label='Unknown bend')
    elif family == 'W02':
        _rectangle(draw, px, prior['room_bounds_ranges_m']['far_x'],
                   prior['opening_uncertainty']['center_y_range_m'], '#f5e5bb', label='Opening search band')
    elif family == 'W04':
        for zone in prior['obstacle_zones']:
            _rectangle(draw, px, zone['x_range_m'], zone['y_range_m'], '#f5e5bb', label='Unknown furniture layout')
    elif family == 'W03':
        uncertainty = prior['staircase_uncertainty']
        end = uncertainty['first_riser_x_range_m'][1]+max(uncertainty['step_count_values'])*uncertainty['tread_range_m'][1]
        _rectangle(draw, px, [uncertainty['first_riser_x_range_m'][0], end], [-.65, .65], '#f5e5bb', label='Unknown stair geometry')
    else:
        interval = prior.get('feature_intervals', {})
        first = interval.get('first_feature_x_range_m', [.7, 1.7])
        last = interval.get('last_feature_x_range_m', [1.8, 4.6])
        half = max(prior.get('corridor_half_width_range_m', prior.get('corridor', {}).get('half_width_range_m', [.55, 1.])))
        passage = prior.get('uncertain_passage_x_interval_m', [min(first), max(last)])
        _rectangle(draw, px, passage, [-half, half], '#f5e5bb', label='Unknown passage geometry')
    start = prior['prior_start_pose_xy_yaw'][:2]
    x, y = px(start); draw.ellipse((x-7, y-7, x+7, y+7), fill='#237e9d')
    draw.text((x+10, y-12), 'Start prior', fill='#237e9d', font=_font(15, True))
    goal = prior['goal_region']
    x, y = px(goal['center_xy'])
    radius = goal.get('radius_m', 0.)
    rx = radius/(xspan[1]-xspan[0])*(width-70); ry = radius/(yspan[1]-yspan[0])*310
    draw.ellipse((x-rx, y-ry, x+rx, y+ry), outline='#72af8d', width=2)
    draw.ellipse((x-7, y-7, x+7, y+7), fill='#41966c')
    draw.text((x-22, y+12), 'Goal direction / region', fill='#317e58', font=_font(13))
    _text(draw, 'Blue-gray: uncertain anchors. Yellow: unknown feature zone; not measured free space.', (20, 485), width-40, 16)
    _text(draw, ' → '.join(prior.get('stage_order', prior.get('topology', []))), (20, 538), width-40, 17, True)
    _text(draw, goal.get('semantic', 'See the saved public prior for the destination definition.'), (20, 592), width-40, 15)
    return picture


def render_scene(run, destination):
    run, destination = Path(run), Path(destination)
    source = {name: sha(run/name) for name in ('model.mjb', 'prior_map.json', 'evaluator_truth.json', 'trajectory.npz')}
    manifest = destination.with_suffix('.json')
    fingerprint = {'sources': source, 'renderer': _RENDERER_SOURCE_SHA256, 'camera_revision': CAMERA_REVISION}
    if destination.is_file() and manifest.is_file():
        record = read_json(manifest)
        if record.get('fingerprint') == fingerprint and record.get('image_sha256') == sha(destination): return record
    model = mujoco.MjModel.from_binary_path(str(run/'model.mjb')); data = mujoco.MjData(model)
    truth, prior = read_json(run/'evaluator_truth.json'), read_json(run/'prior_map.json')
    with np.load(run/'trajectory.npz', allow_pickle=False) as trace:
        data.qpos[:] = trace['qpos'][0]; data.qvel[:] = trace['qvel'][0]
    mujoco.mj_forward(model, data)
    scene = dict(truth)
    scene['start_pose'] = [float(data.qpos[0]), float(data.qpos[1]), 0.]
    observer, cutaway, fit = _observer_fitted(model, data, scene, width=900, height=650)
    picture = Image.new('RGB', (1600, 850), '#f6f8fa'); draw = ImageDraw.Draw(picture)
    identity = truth.get('scene_id', run.name)
    draw.text((22, 15), identity+' | actual realization versus shared coarse prior', fill='#203b4d', font=_font(28, True))
    _text(draw, 'Observer-only geometry at the first recorded state. The controller never receives this left-hand scene view.', (22, 58), 1560, 19)
    picture.paste(observer, (20, 110)); picture.paste(prior_picture(prior), (930, 110))
    _text(draw, 'Exact dimensions, hidden side/offset and runtime pose remain evaluator-only. This is a scene illustration, not a task-success claim.', (22, 777), 1560, 19)
    destination.parent.mkdir(parents=True, exist_ok=True); picture.save(destination)
    record = {'fingerprint': fingerprint, 'image_sha256': sha(destination), 'source_run': str(run),
              'public_prior_sha256': prior_sha256(prior), 'first_recorded_state_only': True,
              'observer_geometry_and_goal_fit': fit,
              'observer_cutaway_geometries': cutaway, 'scene_view_delivered_to_controller': False}
    write_json(manifest, record)
    return record


def scene_destination(run, folder, family, variant):
    run, folder = Path(run), Path(folder)
    identity = '__'.join((f'{family}-V{variant:02d}', sha(run/'model.mjb')[:10], sha(run/'prior_map.json')[:10],
                          sha(run/'trajectory.npz')[:10], 'camera_v'+str(CAMERA_REVISION), _RENDERER_SOURCE_SHA256[:8]))
    return folder/'realizations'/(identity+'.png')


def render_catalog(root, rows_by_family, revision, *, render_images=True, publish=True):
    root = Path(root); folder = root/'scene_overviews'; folder.mkdir(parents=True, exist_ok=True)
    archive = folder/'revisions'/revision; archive.mkdir(parents=True, exist_ok=True)
    entries = []; families = []; cards = []; representative_images = []; aliases=[]
    for family in FAMILIES:
        family_rows = rows_by_family[family]
        chosen = []
        for variant in range(1, 11):
            options = [row for row in family_rows if row['metrics']['variant'] == variant]
            if not options: continue
            # The lowest seed defines the displayed realization, without outcome selection.
            source = min(options, key=lambda row: row['metrics']['seed'])
            run = Path(source['run'])
            image = scene_destination(run, folder, family, variant)
            if render_images:
                render_scene(run, image)
                # Only these convenience aliases are replaced. Immutable scene
                # realizations retain their exact source/renderer provenance.
                aliases.extend([(str(image),str(folder/f'{family}-V{variant:02d}.png')),
                                (str(image.with_suffix('.json')),str(folder/f'{family}-V{variant:02d}.json'))])
            prior = read_json(run/'prior_map.json')
            links = {name: Path(os.path.relpath(run/name, root)).as_posix() for name in ('model.mjb', 'prior_map.json', 'evaluator_truth.json')}
            entry = {'family_id': family, 'variant': variant, 'source_run': str(run),
                     'model_sha256': source['metrics']['model_sha256'], 'public_prior_sha256': prior_sha256(prior),
                     'source_files': links, 'image': image.relative_to(root).as_posix() if image.is_file() else None,
                     'scene_view_is_evaluator_only': True}
            entries.append(entry); chosen.append(entry)
        hashes = sorted({entry['public_prior_sha256'] for entry in chosen})
        family_record = {'family_id': family, 'displayed_variants': len(chosen), 'shared_prior_hashes': hashes,
                         'identical_public_prior_across_variants': len(hashes) == 1 if chosen else None}
        families.append(family_record)
        if chosen and render_images:
            sheet = Image.new('RGB', (1600, ((len(chosen)+1)//2)*425+65), '#edf3f6'); painter = ImageDraw.Draw(sheet)
            painter.text((20, 15), family+' | ten hidden realizations; same public prior', font=_font(28, True), fill='#203b4d')
            for i, entry in enumerate(chosen):
                tile = Image.open(root/entry['image']).convert('RGB'); tile.thumbnail((800, 425))
                sheet.paste(tile, ((i%2)*800, 65+(i//2)*425))
            sheet.save(archive/(family+'_ten_variants.png'))
            aliases.append((str(archive/(family+'_ten_variants.png')),str(folder/(family+'_ten_variants.png'))))
            family_record['archived_variant_sheet'] = (archive/(family+'_ten_variants.png')).relative_to(root).as_posix()
            representative_images.append(Image.open(root/chosen[0]['image']).convert('RGB'))
        image_link = f'<img src="{family}-V01.png">' if chosen and chosen[0]['variant'] == 1 and chosen[0]['image'] else '<p>No recorded variant image is available yet.</p>'
        motion = '; '.join(sorted({row['metrics'].get('executed_motion', row['metrics'].get('feet', row['metrics'].get('arms', 'See exact controller record'))) for row in family_rows}))
        sheet_link = f'<a href="{family}_ten_variants.png">Variant sheet</a> | ' if family_record.get('archived_variant_sheet') else ''
        cards.append(f'<section><h2>{family}</h2><p>Executed motion: {html.escape(motion or "No completed execution record")}</p><p>{len(chosen)} recorded variant layouts. Public prior hashes: {html.escape(str(hashes))}.</p>{image_link}<p>{sheet_link}<a href="../example_videos/{family}/index.html">Actual executed example</a></p></section>')
    if representative_images and render_images:
        overview = Image.new('RGB', (1600, 65+((len(FAMILIES)+1)//2)*425), '#edf3f6'); draw = ImageDraw.Draw(overview)
        draw.text((20, 15), 'Whole-body tactile tasks | exact scene is hidden from the robot', font=_font(27, True), fill='#203b4d')
        for i, picture in enumerate(representative_images):
            picture.thumbnail((800, 425)); overview.paste(picture, ((i%2)*800, 65+(i//2)*425))
        overview.save(archive/'scene_families_overview.png')
        aliases.append((str(archive/'scene_families_overview.png'),str(folder/'scene_families_overview.png')))
    result = {'schema': 'whole_body_scene_catalog_v1', 'revision': revision, 'scenes': entries, 'families': families,
              'description': 'Recorded compiled model and evaluator truth versus exact public coarse prior; no old detailed-prior image reuse'}
    write_json(archive/'scene_registry.json', result)
    style = 'body{max-width:1600px;margin:30px auto;padding:0 20px;font:17px/1.5 system-ui;color:#203b4d;background:#edf3f6}section{background:white;padding:20px;margin:20px 0}img{width:100%}code{overflow-wrap:anywhere}'
    (archive/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><style>'+style+'</style><h1>Actual scenes versus shared prior information</h1><p>Left: observer-only geometry and the actual first saved robot state. Right: the public prior passed to navigation, shared across all variants. Drawings are not task-success evidence.</p>'+''.join(cards)+'</html>', encoding='utf-8')
    # Keep an archive page with a base URL, and an unmodified copy for the
    # current location where relative links have a different parent directory.
    shutil.copy2(archive/'index.html',archive/'current_index.html')
    (archive/'index.html').write_text((archive/'index.html').read_text(encoding='utf-8').replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="../../">',1),encoding='utf-8')
    aliases.append((str(archive/'current_index.html'),str(folder/'index.html')))
    table = ''.join('<tr><td>'+entry['family_id']+f"-V{entry['variant']:02d}"+'</td><td>'+''.join(f'<a href="{link}">{name}</a> &nbsp; ' for name, link in entry['source_files'].items())+'</td></tr>' for entry in entries)
    (archive/'scene_catalog.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><style>'+style+'</style><h1>Recorded scene models and information contracts</h1><p>Binary MuJoCo models are the exact compiled executed scenes. Public priors and evaluator-only truth remain separate.</p><table>'+table+'</table></html>', encoding='utf-8')
    shutil.copy2(archive/'scene_catalog.html',archive/'current_scene_catalog.html')
    (archive/'scene_catalog.html').write_text((archive/'scene_catalog.html').read_text(encoding='utf-8').replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="../../../">',1),encoding='utf-8')
    aliases.append((str(archive/'current_scene_catalog.html'),str(root/'scene_catalog.html')))
    aliases.append((str(archive/'scene_registry.json'),str(root/'current_scene_registry.json')))
    write_json(archive/'publication_aliases.json',aliases)
    if publish:publish_catalog(root,revision)
    return result


def publish_catalog(root,revision):
    root=Path(root)
    for source,destination in read_json(root/'scene_overviews/revisions'/revision/'publication_aliases.json'):
        shutil.copy2(source,destination)
