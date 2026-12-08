# DeepCAD-RT MATLAB Pipeline

## Files
- `DeepCAD_RT_Main.m`: TIFF loading, normalization, optional training, inference, stitching, TIFF export.
- `createDeepCAD3DUNet.m`: 3D U-Net architecture construction.
- `modelGradients.m`: combined L1 and MSE loss.
- `randomTransform3D.m`: spatial data augmentation.
- `rotateXY.m`: rotates each spatial plane.
- `padPatch3D.m`: pads patches to network dimensions.

## Requirements
- MATLAB
- Deep Learning Toolbox
- A compatible checkpoint containing `net` and `epoch`

## Run
1. Put all `.m` files in the same folder.
2. Edit the input, output, and checkpoint paths at the top of `DeepCAD_RT_Main.m`.
3. Keep `numEpochs = 0` to use the existing checkpoint without retraining.
4. Run `DeepCAD_RT_Main.m`.

## Notes
The main script uses the trained network stored in the checkpoint; it does not call `createDeepCAD3DUNet` during inference. Verify checkpoint compatibility before running. Do not commit private experimental TIFF data or personal file paths to a public repository. Retain attribution and comply with the original DeepCAD-RT license.
