"""Compare FlashSAC updates on one identical real replay minibatch at the logging boundary."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import sys
from unittest.mock import patch
import torch
import train_posture_phase1 as experiment

def tensor_state(items):
    def flatten(prefix,v):
        if torch.is_tensor(v): return {prefix:v.detach().clone()}
        if isinstance(v,(list,tuple,dict)):
            return {k:x for i in (v if isinstance(v,dict) else range(len(v))) for k,x in flatten(f"{prefix}/{i}",v[i]).items()}
        return {}
    return {k:v for name,n in items.items() for part,obj in (("weights",n.network),("optimizer",n.optimizer),("scheduler",n.scheduler))
            if obj is not None for k,v in flatten(name+"/"+part,obj.state_dict()).items()}

def main(folder):
    train=experiment.train
    train.runtime.setup_imports(False)
    from flash_rl.agents.flashSAC import update,agent
    plain_target=update._compute_categorical_td_target
    networks=agent._update_networks
    original=train.main
    count=0
    def run(**kw):
        nonlocal count
        count+=1
        # Vector step 100, first learner update. The observer is enabled once at this boundary.
        if count!=147:
            return networks(**kw)
        names=("actor","critic","target_critic","temperature")
        initial=torch.cuda.get_rng_state().clone()
        cpu=torch.get_rng_state().clone()
        modules={k:kw[k] for k in names}
        members=[obj for n in modules.values() for obj in (n.network,n.optimizer,n.scheduler) if obj is not None]
        state=[copy.deepcopy(obj.state_dict()) for obj in members]
        counters={k:n.update_step for k,n in modules.items()}
        def restore():
            for obj,saved in zip(members,state):
                obj.load_state_dict(copy.deepcopy(saved))
            for k,n in modules.items():
                n.update_step=counters[k]
            torch.cuda.set_rng_state(initial)
            torch.set_rng_state(cpu)
        recorded=[]
        # The Network normalization/EMA functions close over parameter objects.
        # Restore the original modules in place to preserve those references.
        torch.use_deterministic_algorithms(True)
        for enabled in (False,False,True):
            restore()
            local={**kw,"batch":{k:v.clone() for k,v in kw["batch"].items()}}
            with ExitStack() as stack:
                if not enabled: stack.enter_context(patch.object(update,"_compute_categorical_td_target",plain_target))
                info=networks(**local)
            recorded.append((tensor_state(modules),torch.cuda.get_rng_state().clone(),torch.get_rng_state().clone(),
                             {k:v.detach().clone() for k,v in info.items()}))
        restore()
        ctrl,a,b=recorded
        delta={k:(a[0][k].double()-b[0][k].double()).abs().max().item() for k in a[0]}
        row=dict(identical_input_rows=len(kw["batch"]["reward"]),actor_updated=kw["do_actor_update"],
                 off_off_max=max((ctrl[0][k].double()-a[0][k].double()).abs().max().item() for k in a[0]),
                 deterministic_audit=True,tensor_count=len(delta),max_abs_difference=max(delta.values()),cuda_rng_equal=torch.equal(a[1],b[1]),
                 cpu_rng_equal=torch.equal(a[2],b[2]),update_info_equal=all(torch.equal(a[3][k],b[3][k]) for k in a[3]))
        (folder/"paired_update.json").write_text(json.dumps(row,indent=2))
        assert row["actor_updated"] and row["max_abs_difference"]==0 and all(row[k] for k in ("cuda_rng_equal","cpu_rng_equal","update_info_equal")),row
        torch.cuda.set_rng_state(initial);torch.set_rng_state(cpu)
        return networks(**kw)
    def short():
        for arg,value in (("--steps","100"),("--save_every","100"),("--logger","console")):
            sys.argv[sys.argv.index(arg)+1]=value
        with patch.object(agent,"_update_networks",run):
            original()
    with patch.object(train,"main",short),patch.object(sys,"argv",[sys.argv[0],str(folder),"B1","42"]):
        experiment.main()
    assert (folder/"paired_update.json").is_file() and len((folder/"support.jsonl").read_text().splitlines())==1
if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
