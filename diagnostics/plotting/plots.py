from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _events(ax, events):
    colours={"collision":"crimson","success":"green","gripper_close":"tab:purple","stuck":"tab:orange","oscillation":"tab:red"}
    for event in events:
        ax.axvline(event.get("step",0), color=colours.get(event.get("type"),"gray"), alpha=.45, lw=.9)


def episode_figures(arrays: dict[str,np.ndarray], events: list[dict[str,Any]], output: Path) -> list[str]:
    """Create the complete per-episode plot set, gracefully omitting unavailable state."""
    plt=_mpl(); output.mkdir(parents=True,exist_ok=True); made=[]; actions=np.asarray(arrays.get("actions",[]),float); n=len(actions); t=np.arange(n)
    if not n: return made
    eef=np.asarray(arrays.get("eef_pos",np.zeros((n,3))),float)
    def save(name): plt.tight_layout(); plt.savefig(output/name,dpi=130); plt.close(); made.append(name)
    fig,axes=plt.subplots(7,1,figsize=(11,12),sharex=True); names=["x","y","z","roll","pitch","yaw","gripper"]
    for i,ax in enumerate(axes): ax.plot(t,actions[:,i]); ax.set_ylabel(names[i]); _events(ax,events)
    axes[-1].set_xlabel("step"); save("actions_by_dimension.png")
    fig,axes=plt.subplots(5,1,figsize=(11,10),sharex=True)
    axes[0].plot(t,np.linalg.norm(actions[:,:6],axis=1));axes[0].set_ylabel("action norm")
    axes[1].plot(t,eef[:,0]);axes[1].set_ylabel("EEF x")
    axes[2].plot(t,np.asarray(arrays.get("privileged__eef_object_distance",np.full(n,np.nan))).reshape(-1)[:n]);axes[2].set_ylabel("EEF-object")
    axes[3].plot(t,np.asarray(arrays.get("privileged__object_target_distance",np.full(n,np.nan))).reshape(-1)[:n]);axes[3].set_ylabel("object-target")
    axes[4].plot(t,np.asarray(arrays.get("latency_s",np.full(n,np.nan)))[:n]);axes[4].set_ylabel("latency s")
    for ax in axes:_events(ax,events)
    save("episode_timeline.png")
    fig,ax=plt.subplots(figsize=(11,4)); ax.plot(t,np.linalg.norm(actions[:,:3],axis=1),label="translation"); ax.plot(t,np.linalg.norm(actions[:,3:6],axis=1),label="rotation"); ax.plot(t,np.linalg.norm(actions[:,:6],axis=1),label="total"); ax.legend(); _events(ax,events); ax.set(title="Action norms",xlabel="step"); save("action_norms.png")
    fig,ax=plt.subplots(3,1,figsize=(11,6),sharex=True)
    for i,name in enumerate("xyz"): ax[i].plot(t,eef[:,i]); ax[i].set_ylabel(f"EEF {name}"); _events(ax[i],events)
    save("eef_xyz.png")
    speed=np.r_[0,np.linalg.norm(np.diff(eef,axis=0),axis=1)]; acc=np.r_[0,np.diff(speed)]; jerk=np.r_[0,np.diff(acc)]
    fig,ax=plt.subplots(3,1,figsize=(11,6),sharex=True)
    for a,v,name in zip(ax,(speed,acc,jerk),("velocity","acceleration","jerk")): a.plot(t,v); a.set_ylabel(name); _events(a,events)
    save("eef_velocity_acceleration_jerk.png")
    fig,axes=plt.subplots(2,1,figsize=(11,5)); axes[0].plot(t,np.var(actions[:,:6],axis=1));axes[0].set_title("Per-step action variance")
    power=np.abs(np.fft.rfft(actions[:,:3],axis=0))**2;axes[1].plot(np.mean(power,axis=1));axes[1].set_title("Translation action PSD")
    save("action_stability_psd.png")
    fig,ax=plt.subplots(2,1,figsize=(11,5),sharex=True); ax[0].plot(t,actions[:,3:6]); ax[0].legend(["roll","pitch","yaw"]); ax[1].plot(t,np.cumsum(actions[:,3:6],axis=0)); ax[1].set_ylabel("cumulative rotation"); _events(ax[0],events); _events(ax[1],events); save("rotation_analysis.png")
    g=np.asarray(arrays.get("gripper_qpos",np.zeros((n,2))),float); fig,ax=plt.subplots(figsize=(11,4)); ax.plot(t,actions[:,6],label="action"); ax.plot(t,g[:,0],label="state"); ax.legend(); _events(ax,events); save("gripper_timeline.png")
    fig,axes=plt.subplots(1,3,figsize=(12,4)); pairs=[(0,1,"XY"),(0,2,"XZ"),(1,2,"YZ")]
    for ax,(a,b,name) in zip(axes,pairs): ax.plot(eef[:,a],eef[:,b]); ax.scatter(eef[0,a],eef[0,b],c="green",label="start"); ax.scatter(eef[-1,a],eef[-1,b],c="red",label="end"); ax.set(title=name,xlabel="xyz"[a],ylabel="xyz"[b]); ax.legend()
    save("eef_trajectory_2d.png")
    fig,axes=plt.subplots(1,3,figsize=(12,3));
    for ax,(a,b,name) in zip(axes,pairs): ax.hist2d(eef[:,a],eef[:,b],bins=20,cmap="Blues");ax.set_title(f"{name} occupancy")
    save("workspace_occupancy.png")
    fig=plt.figure(figsize=(6,5)); ax=fig.add_subplot(111,projection="3d"); ax.plot(eef[:,0],eef[:,1],eef[:,2]); ax.scatter(*eef[0],c="green"); ax.scatter(*eef[-1],c="red"); ax.set_title("3D EEF trajectory"); save("eef_trajectory_3d.png")
    chunks=np.asarray(arrays.get("action_chunk",[]),float)
    if chunks.ndim==3:
        for i,chunk in enumerate(chunks):
            fig,ax=plt.subplots(figsize=(9,3)); im=ax.imshow(chunk.T,aspect="auto",cmap="coolwarm"); ax.set(yticks=range(7),yticklabels=names,xlabel="chunk step",title=f"Action chunk {i}"); fig.colorbar(im,ax=ax); save(f"chunk_{i:03d}_heatmap.png")
    _contact_sheet(arrays, events, output, plt, made)
    return made


def _contact_sheet(arrays,events,output,plt,made):
    front=np.asarray(arrays.get("front",[])); wrist=np.asarray(arrays.get("wrist",[])); n=len(front)
    if not n: return
    steps=sorted(set([0,n//4,n//2,3*n//4,n-1]+[int(e["step"]) for e in events if 0<=int(e.get("step",-1))<n]))
    fig,axes=plt.subplots(2,len(steps),figsize=(3*len(steps),6),squeeze=False)
    for col,step in enumerate(steps):
        axes[0,col].imshow(front[step]); axes[0,col].set_title(f"front {step}"); axes[1,col].imshow(wrist[step] if len(wrist)>step else front[step]); axes[1,col].set_title(f"wrist {step}")
        for ax in axes[:,col]: ax.axis("off")
    plt.tight_layout(); plt.savefig(output/"contact_sheet.png",dpi=120); plt.close(); made.append("contact_sheet.png")
    adapter=np.asarray(arrays.get("front_adapter",[]))
    if len(adapter):
        s=steps[0]; converted=np.moveaxis(adapter[s],0,-1); fig,ax=plt.subplots(1,2,figsize=(8,4)); ax[0].imshow(front[s]); ax[0].set_title("raw front"); ax[1].imshow(np.clip(converted,0,1)); ax[1].set_title("model adapter front"); [a.axis("off") for a in ax]; plt.tight_layout(); plt.savefig(output/"raw_vs_transformed.png",dpi=130); plt.close(); made.append("raw_vs_transformed.png")


def run_figures(rows: list[dict[str,Any]], output: Path) -> list[str]:
    plt=_mpl(); output.mkdir(parents=True,exist_ok=True); made=[]
    if not rows: return made
    numeric=[k for k in rows[0] if isinstance(rows[0].get(k),(int,float,np.number)) and k not in {"episode_id","seed"}]
    successes=np.array([r.get("success",0) for r in rows]);
    # success/failure distributions, robust even with one class
    metrics=[x for x in ("steps","trajectory_length","jerk_mean","rotation_norm_mean","action_norm_mean","latency_p95_s","chunk_disagreement_mae") if x in numeric]
    fig,axes=plt.subplots(len(metrics),1,figsize=(10,max(3,2.2*len(metrics))),squeeze=False)
    for ax,metric in zip(axes[:,0],metrics):
        for value,label,color in [(1,"success","tab:green"),(0,"failure","tab:red")]:
            vals=np.asarray([r.get(metric,np.nan) for r in rows])[successes==value]; vals=vals[np.isfinite(vals)]
            if len(vals): ax.hist(vals,alpha=.55,label=label,color=color)
        ax.set_title(metric); ax.legend()
    plt.tight_layout(); plt.savefig(output/"success_vs_failure_distributions.png",dpi=130); plt.close(); made.append("success_vs_failure_distributions.png")
    selected=[x for x in ("success","collided","steps","jerk_mean","trajectory_length","rotation_norm_mean","action_norm_mean","latency_p95_s","chunk_disagreement_mae") if x in numeric]
    # Correlation is undefined for a single observation. np.corrcoef returns a
    # scalar in that case, which cannot be rendered as a heatmap.
    if len(selected)>1 and len(rows)>1:
        values=np.asarray([[float(r.get(k,np.nan)) for k in selected] for r in rows]); corr=np.corrcoef(np.nan_to_num(values,nan=np.nanmean(values,axis=0)),rowvar=False)
        fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm"); ax.set(xticks=range(len(selected)),xticklabels=selected,yticks=range(len(selected)),yticklabels=selected); plt.setp(ax.get_xticklabels(),rotation=45,ha="right"); fig.colorbar(im,ax=ax); plt.tight_layout(); plt.savefig(output/"correlation_pearson.png",dpi=130); plt.close(); made.append("correlation_pearson.png")
        # Spearman is Pearson on rank order; it is descriptive for a binary success field.
        ranks=np.column_stack([np.argsort(np.argsort(values[:,i])) for i in range(values.shape[1])])
        corr=np.corrcoef(ranks,rowvar=False);fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm");ax.set(xticks=range(len(selected)),xticklabels=selected,yticks=range(len(selected)),yticklabels=selected);plt.setp(ax.get_xticklabels(),rotation=45,ha="right");fig.colorbar(im,ax=ax);plt.tight_layout();plt.savefig(output/"correlation_spearman.png",dpi=130);plt.close();made.append("correlation_spearman.png")
    tasks=sorted({str(r.get("task","unknown")) for r in rows});seeds=sorted({str(r.get("seed","unknown")) for r in rows})
    matrix=np.full((len(tasks),len(seeds)),np.nan)
    for i,task in enumerate(tasks):
        for j,seed in enumerate(seeds):
            vals=[float(r.get("success",0)) for r in rows if str(r.get("task"))==task and str(r.get("seed"))==seed]
            if vals:matrix[i,j]=np.mean(vals)
    fig,ax=plt.subplots(figsize=(max(5,len(seeds)),max(3,len(tasks))));im=ax.imshow(matrix,vmin=0,vmax=1,cmap="RdYlGn");ax.set(xticks=range(len(seeds)),xticklabels=seeds,yticks=range(len(tasks)),yticklabels=tasks,title="Task × seed success");fig.colorbar(im,ax=ax);plt.tight_layout();plt.savefig(output/"task_seed_success_heatmap.png",dpi=130);plt.close();made.append("task_seed_success_heatmap.png")
    return made
