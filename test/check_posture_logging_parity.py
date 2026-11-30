"""TRAINING_SIM. Compare identical 200-step learners with and without passive diagnostics."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch
import torch
import train_posture_phase1 as experiment

def run(folder, enabled):
    train=experiment.train
    train.runtime.setup_imports(False)
    from flash_rl.agents.flashSAC import update
    raw_class=train.TitaFlashSACEnv
    original_td=update._compute_categorical_td_target
    main=train.main
    def short_training():
        for arg,value in (("--steps","200"),("--save_every","200"),("--logger","console")):
            sys.argv[sys.argv.index(arg)+1]=value
        with ExitStack() as stack:
            if not enabled:
                stack.enter_context(patch.object(train,"TitaFlashSACEnv",raw_class))
                stack.enter_context(patch.object(update,"_compute_categorical_td_target",original_td))
            main()
    with patch.object(train,"main",short_training),patch.object(sys,"argv",[sys.argv[0],str(folder),"B1","42"]):
        experiment.main()

def compare(folder):
    files=list(folder.glob("*/console.log"))
    assert len(files)==2
    paths=[Path(p.read_text().rsplit("Checkpoint: ",1)[1].splitlines()[0]) for p in files]
    diffs={}
    def compare_value(a,b,prefix):
        if torch.is_tensor(a):
            assert a.shape==b.shape
            diffs[prefix]=0. if torch.equal(a,b) else (a.to(torch.float64)-b.to(torch.float64)).abs().max().item()
        elif isinstance(a,(list,tuple,dict)):
            assert len(a)==len(b)
            for k in a if isinstance(a,dict) else range(len(a)):
                compare_value(a[k],b[k],prefix+"/"+str(k))
        else:
            assert a==b,(prefix,a,b)
    for filename in ("actor.pt","critic.pt","target_critic.pt","agent_state.pt","reward_normalizer.pt","temperature.pt"):
        a,b=[torch.load(root/filename,map_location="cpu",weights_only=False) for root in paths]
        compare_value(a,b,filename)
    result=dict(checkpoints=[str(p) for p in paths],compared_tensors=len(diffs),max_abs_difference=max(diffs.values()),
                differing_tensors=sum(x>0 for x in diffs.values()),steps=200)
    (folder/"comparison.json").write_text(json.dumps(result,indent=2))
    print(result)
    assert result["max_abs_difference"]==0.
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path);p.add_argument("mode",choices=("on","off","compare"))
    a=p.parse_args()
    if a.mode=="compare": compare(a.folder)
    else: run(a.folder, a.mode=="on")
