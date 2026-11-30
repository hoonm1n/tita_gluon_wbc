"""DESKTOP_DRY_RUN. Plot aligned policy, actuation, and physical signals for the report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze_posture_root_cause import PHASE2, RESULT, WHEELS, arrays, identifier, trace_path
from report_posture_phase1 import read


def trajectories():
    cases=(("H3","forward_12"),("H1","reverse_nominal"),("W1","reverse_high"),
           ("H1","left_high"),("H2","curve"),("H2","curve_right_nominal"),("H3","combined"))
    for arm,case in cases:
        fig,axes=plt.subplots(4,2,sharex="col",figsize=(11,8))
        for model in ("B0",identifier(arm)):
            path=trace_path(model,"sim100",case)
            p,f=arrays(path/"policy.npz"),arrays(path/"physics.npz")
            for j, late in enumerate((False,True)):
                t=p["t_post"]
                keep=t>=50 if late else t<2.5
                phys=f["t_pre"]>=50 if late else f["t_pre"]<2.5
                wheel=f["target"][:,WHEELS]
                dq=f["sensor_dq"][:,WHEELS]
                for ax,axis in ((axes[0,j],0),(axes[1,j],5),(axes[3,j],9)):
                    ax.plot(t[keep],p["body_gt"][keep,axis],label=model.split("_")[0])
                if model=="B0":
                    for ax,axis in ((axes[0,j],0),(axes[1,j],2),(axes[3,j],5)):
                        ax.plot(t[keep],p["command_applied"][keep,axis],color="black",ls=":",label="Applied command")
                ax=axes[2,j]
                line=ax.plot(f["t_pre"][phys],wheel[phys].mean(1),label=model.split("_")[0])[0]
                ax.plot(f["t_pre"][phys],dq[phys].mean(1),ls=":",color=line.get_color())
        for j,label in enumerate(("Transient","Steady state")):
            axes[0,j].set_title(label)
            for i,y in enumerate(("Body vx [m/s]","Body wz [rad/s]","Wheel common [rad/s]","Height [m]")):
                axes[i,j].set_ylabel(y)
            axes[-1,j].set_xlabel("Simulation time [s]")
        axes[0,0].legend(loc="best",fontsize=8)
        fig.suptitle(f"{arm} · {case} · Sim2Sim impratio=100")
        fig.tight_layout()
        fig.savefig(RESULT/f"{arm}_{case}.png",dpi=130)
        plt.close(fig)


def stop_and_contact():
    row = min(read(RESULT/"stop_reference_reward.csv"), key=lambda r: float(r["fixed_minus_actual"]))
    folder = PHASE2/"diagnostics"/row["run"]
    data = arrays(folder/"transitions.npz")
    world, start, end = (int(row[key]) for key in ("world","start","end"))
    sl = slice(start,end)
    t = np.arange(end-start)*.02
    position = data["root_position"][sl,world,:2]
    anchor = data["anchor"][sl,world,:2]
    dist = np.linalg.norm(position-position[0],axis=1)
    fixed = np.linalg.norm(position-anchor,axis=1)
    fig, axes = plt.subplots(3,1,sharex=True,figsize=(9,7))
    axes[0].plot(t,dist,label="From zero-command entry")
    axes[0].plot(t,fixed,label="From active reward anchor")
    axes[0].plot(t,np.abs(data["wheel_error"][sl,world]),label="Actor wheel error")
    axes[0].legend(fontsize=8)
    axes[0].set_ylabel("Displacement [m]")
    latched = data["latch"][sl,world]
    axes[1].plot(t,np.exp(-8*fixed)*latched,label="Current anchor")
    axes[1].plot(t,np.exp(-8*dist)*latched,label="Entry anchor")
    axes[1].legend(fontsize=8)
    axes[1].set_ylabel("Position reward")
    axes[2].plot(t,data["body_velocity"][sl,world,0])
    axes[2].set_ylabel("Body vx [m/s]")
    axes[2].set_xlabel("Time since applied stop [s]")
    fig.tight_layout()
    fig.savefig(RESULT/"stop_reference.png",dpi=144)
    plt.close(fig)
    fig,axes=plt.subplots(3,1,sharex=True,figsize=(9,7))
    for domain in ("sim100","sim1"):
        path=trace_path(identifier("H2"),domain,"curve")
        f=arrays(path/"physics.npz")
        t=f["t_pre"]
        late=t>=50
        c=f["contacts"]
        for index, sign in enumerate(("left","right")):
            name=f"{domain} {sign}"
            use=late & (c[:,index,0]>0)
            axes[0].plot(t[late],c[late,index,1],label=name)
            axes[1].plot(t[use],c[use,index,2],label=name)
            axes[2].plot(t[use],c[use,index,3],label=name)
    for axis, label in zip(axes,("Normal load [N]","Longitudinal slip [m/s]","Lateral slip [m/s]")):
        axis.set_ylabel(label)
    axes[0].legend(fontsize=8,ncol=2)
    axes[-1].set_xlabel("Simulation time [s]")
    fig.tight_layout()
    fig.savefig(RESULT/"curve_contact.png",dpi=144)
    plt.close(fig)


def intervention_plot():
    rows=[r for r in read(RESULT/"interventions.csv") if r["roll"]=="roll+0.0" and r["domain"]=="sim100"
          and r["period"]=="late" and r["mode"] in ("common","differential","legs","all","held_common")]
    wanted=list(dict.fromkeys(r["case"] for r in rows))
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    modes=("common","differential","legs","all","held_common")
    for i,ax in enumerate(axes):
        for j,mode in enumerate(modes):
            values={r["case"]:float(r[("vx","wz")[i]+"_mae_delta_50"]) for r in rows if r["mode"]==mode
                    and r["early_termination"]=="False"}
            ax.barh(np.arange(len(wanted))+(.15*(j-2)),[values.get(case,np.nan) for case in wanted],
                    height=.14,label=mode)
        ax.axvline(0,color="black",lw=.8)
        ax.set_yticks(np.arange(len(wanted)),wanted)
        ax.set_xlabel(("vx MAE change [m/s]","wz MAE change [rad/s]")[i])
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULT/"intervention_effects.png",dpi=144)
    plt.close(fig)


if __name__=="__main__":
    print("[DESKTOP_DRY_RUN] Draw aligned traces and paired intervention effects",flush=True)
    trajectories()
    stop_and_contact()
    if (RESULT/"interventions.csv").is_file():
        intervention_plot()
