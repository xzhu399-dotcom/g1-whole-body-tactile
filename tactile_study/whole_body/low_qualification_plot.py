"""Plot executed motor qualification, explicitly separate from task efficacy."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from tactile_study.restart.controllers.collision_extents import RobotCollisionExtents


def plot(root):
    root=Path(root)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for col,(name,folder) in enumerate((('Prone crawl','low_motor_v01/crawl'),('Compact-guard crouch','low_motor_v02/compact_b'))):
        directory=root/folder
        rows=json.loads((directory/'sampled_motor_response.json').read_text())
        time=np.array([r['time_s'] for r in rows])
        axes[0,col].plot(time,[r['waist_target_rad'] for r in rows],label='Requested residual/fold',color='#0072B2',ls='--')
        axes[0,col].plot(time,[r['waist_actual_rad'] for r in rows],label='Actual waist joint',color='#D55E00')
        axes[0,col].set(title=name,ylabel='Waist pitch (rad)')
        model=mujoco.MjModel.from_binary_path(str(directory/'model.mjb'));data=mujoco.MjData(model)
        extents=RobotCollisionExtents(model)
        if col==0:
            extents.ids=np.array([model.geom('robot__torso_link__torso_link__1').id])
        trajectory=np.load(directory/'trajectory.npz'); sampled=[]
        for t,q in zip(trajectory['time_s'][::5],trajectory['qpos'][::5]):
            data.qpos[:]=q;mujoco.mj_forward(model,data)
            lo,hi=extents.bounds(data,[0,0,1]);sampled.append([t,lo,hi])
        sampled=np.asarray(sampled)
        axes[1,col].plot(sampled[:,0],sampled[:,2],label='Torso upper envelope' if col==0 else 'Whole-body upper envelope',color='#009E73')
        if col==0:
            axes[1,col].plot(sampled[:,0],sampled[:,1],label='Torso lower envelope',color='#CC79A7')
        else:
            axes[1,col].axhline(.94,label='Minimum chosen duct clearance',color='#6F6F6F',ls=':')
        axes[1,col].set(xlabel='Executed simulation time (s)',ylabel='Height above floor (m)')
        for row in range(2):
            axes[row,col].grid(alpha=.18);axes[row,col].legend(frameon=False,fontsize=8,loc='best')
    fig.suptitle('Executed motor qualification: physical waist response and collision envelope',fontsize=14)
    fig.supxlabel('Development, empty floor. The existing learned gaits receive bounded joint targets. This is not navigation success or hardware validation.',fontsize=9)
    fig.savefig(root/'low_motor_response_summary_v2.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    plot('study/tactile_navigation_whole_body/qualification')
