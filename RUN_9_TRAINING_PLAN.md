# Run 9 training plan on JarvisLabs

**Use a JarvisLabs CPU machine for data preparation and one on-demand, four-A100 80 GB container in Noida (IN2) for training.** Google Cloud Storage holds the source release. The Mac only needs the code, logs and small previews. Reserve the 8–10 hours on the four-GPU machine (32–40 GPU-hours) for the pilot, as many complete epochs as the pilot supports, and evaluation. The initial estimate for **50 epochs of both models is 45–78 hours on the four-GPU machine**. For **100 epochs**, it is **89–154 hours**. Those are planning scenarios. Both pretrained checkpoints loaded on CPU, and Run 9 has completed **zero** training epochs.

## Prepare the training release on Jarvis

Start with `gs://apollobirdnonbirdproject/apollo-aot/trainable/`, manifest generation `1796939658834303`. The release audit found **101,115 images, 101,115 box files and 101,115 heatmaps** across eight datasets. . [Source release](https://console.cloud.google.com/storage/browser/apollobirdnonbirdproject/apollo-aot/trainable?project=apollobird)

1. **Correct the geometry.** The release enlarged a 550 × 412 DUT source to 1,623 × 1,216 and then padded it. Run 9 keeps a **fixed 1920 × 1216 letterbox canvas** (decision Dec 11): content is fitted with `scale = min(1920 / width, 1216 / height)`, aspect ratio preserved, centered, upscaling allowed. Verify every row's stored canvas and pad placement; rebuild only deviating rows from their originals. Regenerate boxes and heatmaps when a row is rebuilt. Mask padding during alignment, peak selection and scoring.
  
3. **Build consecutive pairs after assigning splits.** Pair the first frame of a sequence with itself using identity alignment. Singletons remain single-image sequences (decision Dec 11): the planned synthetic-triplet conversion (pan background, move patches, inpaint, regenerate heatmaps) is dropped as too naive, so each singleton contributes exactly one identity self-pair and no synthetic frames exist. Pair count equals frame count: 101,115 pairs, 20,734 identity. 
4. **Check labels and supervision.** The three previously inspected overlays covered two birds and one non-bird from AOD-4, UB-SOD and DUT. Each saved peak was within one stride-4 cell of its labeled center. Repeat across all eight sources, both classes and the fixed-canvas sizes (no synthetic triplets exist). Trace the 2,166 zero-box rows to source annotations. Use confirmed empty frames for negative supervision and exclude unknowns. Record eligible counts by split after these checks.

## Transfer from GCS to Jarvis

**Reuse the prepared release and bring over the originals needed for repairs.** Start the copy on an IN2 CPU VM with a persistent data disk. Fetch the 267,102 manifest-referenced objects and the manifest directly from GCS. The named objects total 76.98 GB of images, 26.00 GB of heatmaps and 0.029 GB of JSON labels in decimal units. With the manifest this is **95.97 GiB**. The original MMFW and DUT archives add **33.72 GiB** for the known repairs. Fetch additional originals if the geometry audit identifies other affected sources. This route preserves verified work and keeps bulk data off the Mac.

| Payload copied once | GCS to Jarvis | Google egress | Transfer time at 100 Mbps | At 300 Mbps |
|---|---:|---:|---:|---:|
| Published triplets and pinned manifest | 95.97 GiB | $11.52 | 2 h 17 min | 46 min |
| Triplets, manifest, MMFW and DUT originals | **129.69 GiB** | **$15.56** | **3 h 06 min** | **1 h 02 min** |
| Triplets, manifest and all eight originals, if needed | 169.21 GiB | $20.30 | 4 h 02 min | 1 h 21 min |
| Eight raw archives and pinned manifest for a full rebuild on Jarvis | 73.28 GiB | $8.79 | 1 h 45 min | 35 min |

These are wire times at sustained **payload** rates. For a practical copy estimate, allow **about 1¾–4½ hours** for the 129.69 GiB route. The faster scenario assumes 300 Mbps and 50 completed file downloads per second. The slower scenario assumes 100 Mbps and 20 files per second. For the prepared files use the longer of byte-transfer time and object-count time, then add time for the two large archives. Remeasure both rates on the first representative batch. Checksum readback, extraction, regeneration, checkpoints and retries are additional. The raw-only option saves about $6.77 in egress against the known-repair route and entails rerunning and verifying the seven-source conversion.

The egress figures use Google's first-tier internet rate to India of **$0.12/GiB**. Budget applicable GCS requests or retrieval, Jarvis prep and storage separately. A 4-vCPU/16 GB CPU VM quoted **₹8.04/hour** and a data disk **₹0.01296 per provisioned GB-hour**. For example, 500 GB costs ₹6.48/hour for as long as retained, plus the instance root disk. Size the disk for peak extracted files, corrected triplets and checkpoints after inspecting source archives. [GCS network pricing](https://cloud.google.com/storage/pricing#network-pricing) · [Jarvis disks](https://docs.jarvislabs.ai/disks) · [Jarvis pricing](https://jarvislabs.ai/pricing)

Copy into a versioned staging directory on `/mnt/disk-<id>` with resumable downloads. Match object generations, sizes and checksums, verify filenames and counts against the pinned manifest, and verify each correction before publishing the new split. Pause the CPU machine and detach the disk before attaching it to the four-GPU container in the same region. Confirm the mount and all four GPU identities before starting the pilot. The copy is paid CPU time and precedes the GPU clock. [Jarvis disk attachment](https://docs.jarvislabs.ai/disks)

## Train W32 and W48 concurrently

| | AOT HRNet-W32 proposal model | AOT HRNet-W48 crop detector |
|---|---|---|
| Initialization | `120_hrnet32_all_2220.pth` | `130_hrnet48_all_2220.pth` plus a trainable bird/non-bird classifier |
| Input | Full-resolution grayscale pair. Frozen CamFlow estimates motion from the bottom 60% and central 90% of the frame, then warps the whole previous frame into current-frame coordinates. | Identical 512 × 512 windows from the aligned previous and current frames, stacked as two channels. |
| Targets | Focal loss on a stride-8 center heatmap for both classes. At 1920 × 1216 the map is 240 × 152. Build targets from corrected boxes. The published maps are stride 4. | Objectness, center offset, box size and bird/non-bird class for the labeled objects in each crop. |
| Sampling | Eligible sequence pairs at natural class frequencies. Select the checkpoint by whole-box coverage of the top three windows on validation recordings. | 50% object-centered, jittered by up to 128 px, 25% W32 proposals including false positives, and 25% random crops from fully annotated frames. Start with eight paired crops per microbatch and two accumulation steps. Seed proposals with pretrained W32 and refresh once from fine-tuned W32 on training recordings. |

At inference, select up to three valid W32 peaks separated by 128 px, shift edge windows inside the image and batch the paired crops together (up to `[3, 2, 512, 512]`). Translate W48 boxes to current-frame coordinates and merge duplicate detections.

## Estimate 50, 75 and 100 epochs

For budgeting, one W32 epoch visits **100,000 eligible training pairs**, and one W48 epoch draws **100,000 paired crops total** at the stated mixture. This is an assumed epoch size until the corrected eight-source train split is frozen. The 50/25/25 crop mixture is applied across those training draws. Record both sampler lengths in the run config.

A previous Jarvis A100 40 GB training run measured **109–112 W32 pairs/s** and **75–77 W48 crops/s** on cached 512 × 512 inputs using related, reconstructed HRNets. A 1920 × 1216 W32 input contains **8.9×** as many pixels. Scaling by pixels alone gives roughly 12 pairs/s on one GPU at that size. For planning, assume **20–35 W32 pairs/s in total across three GPUs** and **40–75 W48 crops/s on the fourth**. The published Run 9 models, true image-size distribution, alignment, disk reads and multi-GPU scaling can move the result outside these ranges (`airtrack-reproduction` A100 shard & decoded timing logs).

| Epochs **per model** | W32 training | W48 training, concurrent | Four-GPU elapsed time including overhead | Four-GPU compute at ₹563.76/hour |
|---:|---:|---:|---:|---:|
| 50 | 40–69 h | 19–35 h | **45–78 h** | **₹25,450–43,910** |
| 75 | 60–104 h | 28–52 h | **67–116 h** | **₹37,760–65,440** |
| 100 | 79–139 h | 37–69 h | **89–154 h** | **₹50,060–86,980** |

Use the **longer** trainer time because both run simultaneously. The table assumes the same four GPUs stay rented throughout. It includes 45 minutes for the pilot, 45 minutes for final evaluation and a provisional 10% on training wall time for validation, checkpointing and the proposal refresh. Transfer and CPU preparation happen first. For actual counts and pilot rates, compute each model's training seconds as `epochs × samples_per_epoch / aggregate_samples_per_second` and replace the overhead allowances with measured times. Doubling the W48 crop budget doubles its training time and can make it the slower stage.

## Pilot, budget and handoff

At 05:35 IST on December 11 the Jarvis account showed four free A100 80 GB devices in IN2 at **₹140.94 per GPU-hour** and **₹4,117.05** in cash. Check stock, wallet and the four-device allocation together at launch. Eight to ten hours on all four costs **₹4,510–5,638 for compute**. At that snapshot the wallet needed another **₹393–1,521** before CPU, disks or other charges. Keep the **$250 all-in cap** and the **ten-hour maximum** unless Anuj approves a change. Use the account's billing currency and the actual exchange rate for that decision. Include earlier preparation spend, GCS reads and transfer, Jarvis CPU, root and data disks, GPU time and any applicable tax. [Jarvis India pricing](https://jarvislabs.ai/in)

For comparison with the dollar cap, the public USD rate of **$5.96/hour for all four** gives approximately **$269–464 for 50 epochs** or **$529–920 for 100** in GPU compute alone under these assumptions. Both scenarios exceed the current time allowance and even the low end exceeds $250 at the USD list price. [Jarvis USD pricing](https://jarvislabs.ai/pricing)

Before the long run, overfit a fixed sample containing both classes, an edge object and a confirmed empty. Check W32 peaks for both classes and W48 class/box outputs mapped back to full-frame coordinates. Interrupt and resume each trainer, including model, optimizer, scheduler and step. Compare the next update with an uninterrupted run.

Use the **first 45 minutes** of paid GPU time for the smoke checks and concurrent benchmark on representative real batches. Compare **3 GPUs for W32 + 1 for W48** with **2 + 2**. Measure steady-state aggregate samples/s for each trainer, including reads, alignment and optimizer steps. Check representative image sizes, batch size, worker counts, CPU threading, peak memory and validation cost. Select the split predicting the earliest completion of both models. If smoke checks need longer, include that time in the revised forecast.

With 100,000 samples per model and the rates above, the authorized **8–10 hour window buys roughly 4–9 whole epochs of both models**, including the same overhead allowance. Reforecast after the pilot and report achievable epochs, remaining cash and any additional time and money required for 50 or 100. Keep the final 45 minutes for checkpoint reload and held-out evaluation. Report top-three proposal coverage, end-to-end AP50, recall, false positives per scoreable frame, and the bird/non-bird confusion counts. No synthetic stills exist in Run 9; the singleton identity pairs are reported in the same real-sequence breakdown.

Publish stage, completed/total, rate, elapsed time, ETA and retries from transfer start. During training track each model separately. Save resumable states and selected checkpoints to the data disk, verify reload and export, then pause the GPU container and verify its status. Record the Run 9 split, initial weights, throughput, completed epochs, selected checkpoints, metrics and evaluation split in [MODEL_TRAINING.md](MODEL_TRAINING.md).

additional comments :
Ignore the published splits 
the number of images may have increased slightly. it's fine. nothing else changes about these steps 
javas labs should be accessible both via browser and via cli https://docs.jarvislabs.ai/cli 
