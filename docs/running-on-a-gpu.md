# Running on a GPU with RunPod

**Pod:** one 48 GB card (A40, L40S or RTX A6000), on-demand, not spot: runs don't resume from
checkpoints yet. Peak memory should be about 12.5 GB (simulated; the pilot measures it), and a 0.5B model
under HF `generate` is limited by per-token latency, not FLOPs, so an A100/H100 costs 2–4x more
for little speedup. A 24 GB card (RTX 4090, L4) should fit too, but we haven't run on one yet: check
`memory/peak_gb` in the pilot. Any recent "RunPod PyTorch" template works (uv installs
its own torch; the template only needs to supply the NVIDIA driver). **Filter hosts by CUDA
version ≥ 13.0** when deploying: `uv.lock` pins a CUDA 13 torch build, which needs driver ≥ 580,
and on older hosts `torch.cuda.is_available()` is False (`gpu_setup.sh` fails fast if so). Set the container disk to
20 GB, and tick **SSH terminal access** / expose TCP port 22. Add your SSH public key under RunPod
account settings first.

**Storage: a network volume, not a pod volume.** Create one network volume (50 GB) once, under
Storage, in a data center that has your GPU in stock, and attach it to every pod at `/workspace`
(choosing it when you deploy limits the GPU list to that data center). Don't add a pod volume. A pod
volume belongs to one physical host: if that host's GPUs are taken when you come back, the pod can't
restart and its results are stuck there (see [What went wrong](../README.md#what-went-wrong)). A network volume can be mounted by
any pod in its data center, including a cheap CPU pod. So the caches carry over to the next pod, and
you can terminate pods instead of stopping them.

RunPod won't create a network volume with less than $5 in the account (seen on 2026-12-24). Below
that, a pod volume works if you copy `runs/`, `evals/` and `checkpoints/` to your machine while the
run is going, and check the copy before deleting the pod, because deleting it deletes the volume.

Use the pod's **"SSH over exposed TCP"** command (`ssh root@<ip> -p <port>`), not the
`ssh.runpod.io` proxy: the proxy doesn't support rsync or scp.

```bash
# 1. on the pod: clone onto the network volume, one folder per pod. Pods running at the same time
#    must not share a checkout: two writers on one runs/store.sqlite over a network filesystem can
#    corrupt it. A clone (not a file copy) means every run records the exact commit it ran
#    (runs.git_sha). Commit and push before launching.
mkdir -p /workspace/${RUNPOD_POD_ID:?} && cd /workspace/$RUNPOD_POD_ID  # :? = stop if unset
git clone https://github.com/Padraigobrien08/what-grpo-changes.git  # add -b <branch>
# 2. on the pod: tmux, rsync, uv, shared caches on /workspace, CUDA check, model + data, tests
cd what-grpo-changes && bash scripts/gpu_setup.sh && source ~/.bashrc
# 3. pilot (20 steps): check memory/peak_gb, time per step, adv/zero_group_frac
#    PYTHONUNBUFFERED=1: piped into tee, Python block-buffers stdout and the log looks frozen.
tmux new -s pilot 'PYTHONUNBUFFERED=1 uv run train --config trainer/configs/gsm8k_grpo.yaml \
  --override train.steps=20 --override eval.every=20 --override name=gsm8k-pilot 2>&1 | tee pilot.log'
# 4. full run (~2.5 h on an A40). Stops the pod when training ends, crash or not, so an overnight
#    run doesn't bill idle GPU hours. Detach with Ctrl-b d; reattach with: tmux attach -t train
#    RUNPOD_POD_ID/RUNPOD_API_KEY live in /etc/rp_environment, which non-interactive shells skip.
#    Verified on 2026-11-24: the stop worked with the pod's own key (train.log ends with
#    `pod "<id>" stopped`), even though `runpodctl get pod` answered Unauthorized with it.
tmux new -s train 'source /etc/rp_environment; PYTHONUNBUFFERED=1 uv run train \
  --config trainer/configs/gsm8k_grpo.yaml 2>&1 | tee train.log; runpodctl stop pod $RUNPOD_POD_ID'
# 5. pull results back (from your machine), then fold them into your local store. Any pod with
#    the volume attached will do: if the training pod is gone, deploy a CPU pod on the volume.
#    ls /workspace lists one folder per training pod.
rsync -az -e 'ssh -p <port>' root@<ip>:/workspace/<pod-id>/what-grpo-changes/runs/ runs/pulled/<pod-id>/
uv run runstore merge runs/pulled/<pod-id> runs  # store directories, not .sqlite files
```

**Cost controls.**
- RunPod is prepaid: load only what you're willing to spend (e.g. $20). That's a hard cap.
- Pilot before the full run. It takes ~15 minutes, and a bad config shows up in the first few
  steps (OOM, zero-advantage fraction near 1, eval accuracy falling).
- Stop or terminate the pod whenever you're not using it. Everything in `/workspace` (code, venv,
  caches, runs, checkpoints) is on the network volume, so it's kept either way. Terminating is
  safer: a stopped pod can only restart on its own host, while a new pod on the volume can use
  any free GPU in the data center. On a new pod, rerun steps 1–2 (fast: the caches are shared).
- The network volume bills per GB per month whether or not a pod is attached. Delete it once the
  results and any checkpoints you need are pulled back.
- Kill a run early if `eval/accuracy` is flat or falling after ~100 steps.

Watch the `eval @ step` lines: greedy accuracy on a fixed 500-problem GSM8K test subset, scored
before step 1 (the base model) and every 25 steps. Judge a run by that, not by training reward.
The final policy is saved to `checkpoints/<run_id>/` for [evaluation](evaluation.md).
