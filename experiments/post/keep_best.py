"""Keep a copy of the checkpoint with the lowest held-out loss: exealm.train.sft overwrites <out>/model.pt every
--save_every steps. Polls the run's log every 5 minutes; after each save whose step has the best eval so far, copies
model.pt to model_best.pt (and the tokenizer to tokenizer_best.json) and notes the step in best.json. Stops after the
trainer's process is gone and the last save is checked. Standard library only, so the system python3 runs it.

    nohup python3 experiments/post/keep_best.py runs/sft_v1_exealm_3b <trainer pid> > keep_best.log 2>&1 &

The 0.5B SFT run's held-out loss rose after step 2000 (docs/chat_and_agents.md section 10), and a 3B checkpoint is
12 GB, so one copy of the best is kept, not every save.
"""
import json, os, shutil, sys, time
run, pid = sys.argv[1], int(sys.argv[2])
best_path = os.path.join(run, "best.json")

def alive():
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

def check():
    best = json.load(open(best_path)) if os.path.exists(best_path) else dict(step=None, val_loss=float("inf"))
    evals, saves = {}, []
    for line in open(os.path.join(run, "log.jsonl")):
        d = json.loads(line)
        if d.get("event") == "eval":
            evals[d["step"]] = d["val_loss"]
        elif d.get("event") == "save":
            saves.append(d["step"])
    if not saves:
        return
    s = saves[-1]
    if s in evals and evals[s] < best["val_loss"] and s != best["step"]:
        tmp = os.path.join(run, "model_best.tmp")
        shutil.copyfile(os.path.join(run, "model.pt"), tmp)
        os.replace(tmp, os.path.join(run, "model_best.pt"))
        shutil.copyfile(os.path.join(run, "tokenizer.json"), os.path.join(run, "tokenizer_best.json"))
        json.dump(dict(step=s, val_loss=evals[s], copied=time.strftime("%Y-%m-%d %H:%M:%S")), open(best_path, "w"))
        print(time.strftime("%H:%M"), "best is now step", s, "val", evals[s], flush=True)

while alive():
    check()
    time.sleep(300)
check()
print("trainer gone; final best:", open(best_path).read() if os.path.exists(best_path) else None, flush=True)
