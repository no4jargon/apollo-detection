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

## Sync the active dataset

Use the existing dataset directory for routine updates. The local `data031226/` and `data031226_metadata/` trees are authoritative. The splitter uses the sibling metadata folder to group recordings. For Run 6, the local training tree excludes AVID and the local held-out test tree still includes its AVID frames. Match each tree to its local counterpart.

From the Mac, run `jl ssh "$VM" --print-command` and set `APOLLO_SSH` to the SSH program and options, and `APOLLO_SSH_HOST` to the final `user@host` argument. Refresh both after a VM resume if its SSH endpoint changes. Confirm that any external local source volumes are mounted. The `-L` option copies the bytes behind symlinks.

```sh
APOLLO_DISK=/home/ubuntu/apollo
APOLLO_DATASET=v2
APOLLO_LOCAL_DATA="$PWD"  # Apollo project root on the Mac
APOLLO_PUBLISHED="$APOLLO_DISK/datasets/$APOLLO_DATASET"

apollo_dataset_sync() {
  for tree in data031226 data031226_metadata; do
    rsync -rLc --delete --itemize-changes "$@" -e "$APOLLO_SSH" \
      "$APOLLO_LOCAL_DATA/$tree/" "$APOLLO_SSH_HOST:$APOLLO_PUBLISHED/$tree/" || return 1
  done
}
apollo_dataset_sync --dry-run
```

Review the planned additions, changes and deletions in both named trees, including removals from train. Run `apollo_dataset_sync` to apply them, then repeat `apollo_dataset_sync --dry-run`. Exit code zero and empty itemized output verify that both trees match by checksum. Private, transient staging can be discarded after verification.

### Publish a separate version when needed

To preserve an older dataset snapshot under its own name, choose an unused version identifier and a private staging path.

```sh
APOLLO_DATASET=your-new-version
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

The second `rsync` is a checksum dry run. Check for exit code zero and empty itemized output before publishing. The publish command refuses to replace an existing version. Keep the separate snapshot available for runs that require it.

```sh
jl exec "$VM" -- sh -c \
  'test -d "$1/data031226_metadata" &&
   { { test -d "$1/data031226/train/images" &&
       test -d "$1/data031226/train/bounding_box_classes" &&
       test -d "$1/data031226/test/images" &&
       test -d "$1/data031226/test/bounding_box_classes" &&
       test -f "$1/data031226/test.txt" &&
       test -f "$1/data031226_metadata/split_manifest.json"; } ||
     { test -d "$1/data031226/images" &&
       test -d "$1/data031226/bounding_box_class"; }; } &&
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

## Run 6 on two H100s

Run 6 uses the existing dataset at `/home/ubuntu/apollo/datasets/v2`, updated in place. Its frozen training and validation lists exclude AVID and keep Run 3’s original assignments for the remaining images. The dataset still includes the separate held-out AVID test frames. Stage the recipe's `source-splits/` and `effective-splits/` directories from `experiments/rgb-768x480-convnext-tiny-yolox/` under `/home/ubuntu/apollo/splits/v2/run6/`. The trainer reads the two source lists and applies the native-crop audit. Compare its resulting `train.txt`, `val.txt`, and `native_crop_audit.json` with the files in `effective-splits/`. Stage the pinned DINOv3 weights before launch. [Run 6 input hashes](MODEL_TRAINING.md#run-6--rgb-convnext-tiny--yolox)

```sh
APOLLO_RUN=rgb-768x480-convnext-tiny-yolox
APOLLO_DISK=/home/ubuntu/apollo
APOLLO_RUN6_DATA="$APOLLO_DISK/datasets/v2/data031226"
APOLLO_RUN6_SPLITS="$APOLLO_DISK/splits/v2/run6/source-splits"
APOLLO_DINO_WEIGHTS="$APOLLO_DISK/weights/dinov3-convnext-tiny.safetensors"
python3 utils/jarvis.py launch --machine "$VM" --code-dir "$APOLLO_CODE" \
  --experiments "$APOLLO_EXPERIMENTS" --run-id "$APOLLO_RUN" \
  --data-root "$APOLLO_RUN6_DATA" --dataset-version v2 --gpus 2 \
  --config configs/rgb-768x480-convnext-tiny-yolox.yml \
  --splits "$APOLLO_RUN6_SPLITS" --pretrained "$APOLLO_DINO_WEIGHTS" \
  --stop-after-epoch 1
```

The recipe uses FP16 and batch size 32 on each H100. The 38,410 effective training frames yield 601 optimizer steps per epoch. Use the first epoch to measure steady training step time and the validation and checkpoint interval. Resume the same experiment on the same code and dataset to continue to epoch 200 once those timings are recorded.

## Run 7 on two H100s

Use the existing `v2` data and Run 6 source lists above. This 50-epoch FP16 fine-tune uses a fresh optimizer and loads all encoder, pyramid and head weights from the selected Run 6 checkpoint. The four input planes and heatmap weights are defined by the existing `gray3_heatmap` input mode. [Run 7 recipe](configs/gray3-heatmap-768x480-convnext-tiny-yolox.yml) · [Run 7 record](MODEL_TRAINING.md#run-7--temporal-convnext-tiny-and-yolox)

```sh
APOLLO_DISK=/home/ubuntu/apollo
APOLLO_RUN7=gray3-heatmap-768x480-convnext-tiny-yolox
python3 utils/jarvis.py launch --machine "$VM" --code-dir "$APOLLO_CODE" \
  --experiments "$APOLLO_DISK/experiments" --run-id "$APOLLO_RUN7" \
  --config "configs/$APOLLO_RUN7.yml" --dataset-version v2 --gpus 2 \
  --data-root "$APOLLO_DISK/datasets/v2/data031226" \
  --splits "$APOLLO_DISK/splits/v2/run6/source-splits" \
  --init-from "$APOLLO_DISK/experiments/rgb-768x480-convnext-tiny-yolox/best_checkpoint.pt"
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

`finish` requires a completed trainer manifest, both checkpoints, TensorBoard events, metrics, `train.txt`, and `val.txt`. It verifies the local artifacts before proceeding. Include `--pause` only when the VM is ready to pause, including any unrelated jobs on it. Without `--pause`, the VM stays running. Pause stops GPU billing and retains storage. [JarvisLabs lifecycle](https://docs.jarvislabs.ai/cli#jl-pause-machine_id)
