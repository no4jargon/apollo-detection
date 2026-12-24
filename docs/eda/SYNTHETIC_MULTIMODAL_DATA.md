# Synthetic multimodal data workstream

Generate a synthetic thermal image from a single RGB photo by reconstructing the visible surfaces in 3D, assigning them temperatures, and rendering them through a virtual infrared camera. The first milestone is one aligned RGB, depth, segmentation, and thermal sample for Apollo Detection.

**Pipeline** · RGB image → depth and segmentation → 3D backprojection → surface temperatures and emissivity → IR-Synth render → 2D thermal image

## From RGB to thermal

1. **Estimate depth and segment the image.** Generate depth and object masks on the same pixel grid with separate models. Use Apple Depth Pro 2 as the initial research baseline because it outputs estimated depth in metres. Compare Marigold V2 after aligning its default relative log-depth predictions to metric references. Apple licenses the Depth Pro 2 weights for non-commercial research. [Depth Pro 2 outputs](https://github.com/apple-aiml-research/ml-depth-pro-2#outputs) · [Depth Pro 2 license](https://github.com/apple-aiml-research/ml-depth-pro-2#license) · [Marigold V2 checkpoints](https://github.com/huawei-bayerlab/marigold-v2#checkpoints)
2. **Build the visible scene in Blender.** Backproject pixels using the source camera intrinsics and estimated depth. Mesh the surfaces, break connections across large depth jumps, and use the masks to identify regions for thermal assignment. A single photo provides geometry only for the surfaces visible from its camera, so shifted viewpoints can expose gaps.
3. **Assign a thermal state and render.** Set plausible surface temperatures by region and emissivity by material. IR-Synth uses those inputs to model the infrared signal and render a 2D thermal frame from the Blender scene. Use the source camera pose, intrinsics, and resolution to register the render to the original RGB. [IR-Synth documentation](https://lorenzozanizz.github.io/ir-synth/)

## First experiment

Start with one RGB scene containing a warm object against a cooler background. Render it twice from the source viewpoint, changing only the object's assigned temperature. Check that the thermal region aligns with its segmentation mask and that its signal changes in the expected direction on a fixed intensity scale. Save the source RGB, depth, masks, both thermal frames, camera parameters, and the temperature and emissivity settings. Compare with a real paired RGB and thermal capture before using the output to evaluate a detector.
