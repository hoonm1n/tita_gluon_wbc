"""Run the sim2sim screens for sealed Phase 1 snapshots while training continues."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
MJ = Path.home()/"venvs/tita_mjlab/bin/python"
ROS = Path.home()/"venvs/tita_wbc_jazzy/bin/python"
SCRIPT=ROOT/"test/evaluate_posture_phase1.py"

def wait_snapshot(root, label, step):
    while True:
        for p in sorted(root.parent.glob("tita_mjlab_*_args.json"),reverse=True):
            args=json.loads(p.read_text())
            if args.get("run_name")!="posture_P1_"+label:
                continue
            prefix=p.name.removesuffix("_args.json")
            ckpt=ROOT/"mj_lab/logs/flash_sac"/prefix/("model_"+str(step))
            if (ckpt/"ddt.json").is_file():
                return ckpt
        time.sleep(10)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("labels",nargs="+")
    args=p.parse_args()
    root=args.root.resolve()
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    for label in args.labels:
        for step,suite in ((5000,"mid"),(10000,"screen")):
            ckpt=wait_snapshot(root,label,step)
            folder=root/"eval"/(label+"_"+str(step))
            folder.mkdir(exist_ok=True)
            with (folder/"evaluation.log").open("a") as log:
                for python,task in ((MJ,"export"),(ROS,suite)):
                    subprocess.run([python,SCRIPT,folder,ckpt,task],check=True,stdout=log,stderr=log)
            (folder/"complete.json").write_text(json.dumps(dict(checkpoint=str(ckpt),step=step,
                    actor=json.loads((ckpt/"ddt.json").read_text())["actor_sha256"]),indent=2))
            print(label,step,flush=True)
if __name__=="__main__":
    main()
