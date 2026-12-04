# Train Apollo on a JarvisLabs GPU VM

Use an on-demand GPU VM with a persistent disk. SSH is useful for setup and debugging. From the Mac, use `utils/jarvis.py` to sync code, launch training, check progress, resume, and fetch the experiment. Both launch paths invoke the same VM command and use one `torchrun` process per requested GPU.

## Prepare the VM once

Install the JarvisLabs CLI on the Mac with `uv tool install jarvislabs` and connect it with `jl setup`. Select an existing on-demand VM or create one in JarvisLabs with your chosen GPUs and disk. Set `VM` to the instance's numeric ID in the examples below. [JarvisLabs CLI](https://docs.jarvislabs.ai/cli) · [VM setup](https://docs.jarvislabs.ai/vm/)

```sh
jl ssh "$VM"
# On the VM:
nvidia-smi
python3 --version
uv --version
findmnt --target /home/jl_fs
```

Install `uv` on the VM if needed and make it available to a non-interactive login shell. Confirm the disk is mounted before copying data. The examples use `/home/jl_fs/apollo`, which is on a JarvisLabs Shared Filesystem. Substitute the persistent mount already attached to your VM if it uses another path. The staged code, data, and experiments live in separate directories. [JarvisLabs shared storage](https://docs.jarvislabs.ai/filestorage) · [VM environments](https://docs.jarvislabs.ai/environment)

## Stage a dataset version once

Start with a local version directory containing parallel `data031226/` and `data031226_metadata/` trees. Confirm any external source volumes are mounted. The `-L` option below copies the bytes behind symlinks, including images stored on mounted volumes on the Mac.

From the Mac, run `jl ssh "$VM" --print-command` and set `APOLLO_SSH` to the SSH program and options, and `APOLLO_SSH_HOST` to the final `user@host` argument. Refresh both after a VM resume if its SSH endpoint changes.

```sh
APOLLO_DISK=/home/jl_fs/apollo
APOLLO_DATASET=v1
APOLLO_LOCAL_DATA=/absolute/path/to/frozen/dataset-version
APOLLO_UPLOAD="$APOLLO_DISK/datasets/.$APOLLO_DATASET-upload"
APOLLO_PUBLISHED="$APOLLO_DISK/datasets/$APOLLO_DATASET"

jl exec "$VM" -- mkdir -p "$APOLLO_UPLOAD"
rsync -aL --partial -e "$APOLLO_SSH" \
  "$APOLLO_LOCAL_DATA/data031226" "$APOLLO_LOCAL_DATA/data031226_metadata" \
  "$APOLLO_SSH_HOST:$APOLLO_UPLOAD/"
rsync -rLnc --delete --itemize-changes -e "$APOLLO_SSH" \
  "$APOLLO_LOCAL_DATA/data031226" "$APOLLO_LOCAL_DATA/data031226_metadata" \
  "$APOLLO_SSH_HOST:$APOLLO_UPLOAD/"
```

The second `rsync` is a checksum dry run. Check for exit code zero and empty itemized output before publishing. The publish command refuses to replace an existing version. Keep published versions available for resume, and stage a new version when images, labels, or provenance change.

```sh
jl exec "$VM" -- sh -c \
  'test -d "$1/data031226/images" &&
   test -d "$1/data031226/bounding_box_class" &&
   test -d "$1/data031226_metadata" &&
   test ! -e "$2" &&
   mv -nT -- "$1" "$2" &&
   test ! -e "$1"' \
  apollo-publish "$APOLLO_UPLOAD" "$APOLLO_PUBLISHED"
```

## Sync code and start training from the Mac

Run from the Apollo project root. `sync-code` includes the training and prediction entry points, dependencies, models, tasks, utilities, and configs. It prints a snapshot path derived from the selected files' contents and Git revision. An edited local model or config creates a new path. Preserve the path used to start an experiment.

```sh
APOLLO_CODE=$(python3 utils/jarvis.py sync-code \
  --machine "$VM" --code-store "$APOLLO_DISK/code")
APOLLO_EXPERIMENTS="$APOLLO_DISK/experiments"
APOLLO_DATA_ROOT="$APOLLO_PUBLISHED/data031226"
APOLLO_RUN=avid-smoke-01
APOLLO_GPUS=1

APOLLO_REMOTE=(--machine "$VM" --code-dir "$APOLLO_CODE" \
  --experiments "$APOLLO_EXPERIMENTS" --run-id "$APOLLO_RUN")
APOLLO_INPUT=(--data-root "$APOLLO_DATA_ROOT" \
  --dataset-version "$APOLLO_DATASET" --gpus "$APOLLO_GPUS")

python3 utils/jarvis.py launch "${APOLLO_REMOTE[@]}" "${APOLLO_INPUT[@]}" \
  --config configs/avid-smoke.yml --stop-after-epoch 1
python3 utils/jarvis.py status "${APOLLO_REMOTE[@]}"
```

The launch response includes a JarvisLabs run ID for `jl run logs <jarvis-run-id> --tail 50`. Apollo's run ID names the persistent experiment and stays the same when a new JarvisLabs job resumes it. `status` reports whether the Apollo launcher is active, the latest trainer manifest, and the tail of the training log.

After the smoke job stops after epoch one, resume the same run and verify it reaches completion. Use the original code snapshot, dataset version, and GPU count. A fresh run can select another recipe or use `--init-from` to start from an Apollo checkpoint. For a full AVID run, use a new ID, `--config configs/avid.yml`, and omit `--stop-after-epoch`. `training.batch_size` is per GPU.

```sh
python3 utils/jarvis.py launch "${APOLLO_REMOTE[@]}" "${APOLLO_INPUT[@]}" --resume
python3 utils/jarvis.py status "${APOLLO_REMOTE[@]}"
```

## Launch manually over SSH

Use the same snapshot and paths on the VM. The command stays in the foreground, which lets you see a traceback or an environment error directly. Use a new run ID when exercising the fresh path and add `--resume` in place of `--config` to recover an interrupted experiment.

```sh
python3 "$APOLLO_CODE/utils/jarvis.py" vm-launch \
  --experiments "$APOLLO_EXPERIMENTS" --run-id "$APOLLO_RUN" \
  --data-root "$APOLLO_DATA_ROOT" --dataset-version "$APOLLO_DATASET" \
  --gpus "$APOLLO_GPUS" --config configs/avid-smoke.yml
```

The launcher executes `uv run --locked torchrun --standalone --nnodes=1 --nproc-per-node=<GPUs> train.py ...` from the snapshot. To diagnose CUDA or a missing dependency before training, run `uv sync --locked` in the snapshot and check `uv run --locked python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())'`. [PyTorch torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html)

## Fetch the experiment and finish

```sh
python3 utils/jarvis.py fetch "${APOLLO_REMOTE[@]}"
python3 utils/jarvis.py finish "${APOLLO_REMOTE[@]}" --pause
```

`fetch` copies an inactive experiment to `experiments/<run-id>/` on the Mac, or to `--output <directory>`, and verifies its file hashes. Use a distinct output path if you want to inspect an interrupted copy and later fetch the completed run. An identical local copy can be reused. A differing local copy is preserved and the command exits with an error.

`finish` requires a completed trainer manifest, both checkpoints, TensorBoard events, metrics, and split files. It verifies the local artifacts before proceeding. Include `--pause` only when the VM is ready to pause, including any unrelated jobs on it. Without `--pause`, the VM stays running. Pause stops GPU billing and retains storage. [JarvisLabs lifecycle](https://docs.jarvislabs.ai/cli#jl-pause-machine_id)
