function lgraph = createDeepCAD3DUNet(initialFeatureMaps,networkPatchT,networkPatchY,networkPatchX)
% Construct the 3D U-Net architecture included in the supplied script.
% The main pipeline loads a trained network from the checkpoint instead.
f=initialFeatureMaps;
layers = [
 image3dInputLayer([networkPatchY networkPatchX networkPatchT 1],'Normalization','none','Name','input')
 convolution3dLayer(3,f,'Padding','same','Name','enc1_conv1')
 reluLayer('Name','enc1_relu1')
 convolution3dLayer(3,f,'Padding','same','Name','enc1_conv2')
 reluLayer('Name','enc1_relu2')
 maxPooling3dLayer(2,'Stride',2,'Name','pool1')
 convolution3dLayer(3,2*f,'Padding','same','Name','enc2_conv1')
 reluLayer('Name','enc2_relu1')
 convolution3dLayer(3,2*f,'Padding','same','Name','enc2_conv2')
 reluLayer('Name','enc2_relu2')
 maxPooling3dLayer(2,'Stride',2,'Name','pool2')
 convolution3dLayer(3,4*f,'Padding','same','Name','enc3_conv1')
 reluLayer('Name','enc3_relu1')
 convolution3dLayer(3,4*f,'Padding','same','Name','enc3_conv2')
 reluLayer('Name','enc3_relu2')
 maxPooling3dLayer(2,'Stride',2,'Name','pool3')
 convolution3dLayer(3,8*f,'Padding','same','Name','enc4_conv1')
 reluLayer('Name','enc4_relu1')
 convolution3dLayer(3,8*f,'Padding','same','Name','enc4_conv2')
 reluLayer('Name','enc4_relu2')
 transposedConv3dLayer(2,4*f,'Stride',2,'Cropping','same','Name','up3')
 depthConcatenationLayer(2,'Name','concat3')
 convolution3dLayer(3,4*f,'Padding','same','Name','dec3_conv1')
 reluLayer('Name','dec3_relu1')
 convolution3dLayer(3,4*f,'Padding','same','Name','dec3_conv2')
 reluLayer('Name','dec3_relu2')
 transposedConv3dLayer(2,2*f,'Stride',2,'Cropping','same','Name','up2')
 depthConcatenationLayer(2,'Name','concat2')
 convolution3dLayer(3,2*f,'Padding','same','Name','dec2_conv1')
 reluLayer('Name','dec2_relu1')
 convolution3dLayer(3,2*f,'Padding','same','Name','dec2_conv2')
 reluLayer('Name','dec2_relu2')
 transposedConv3dLayer(2,f,'Stride',2,'Cropping','same','Name','up1')
 depthConcatenationLayer(2,'Name','concat1')
 convolution3dLayer(3,f,'Padding','same','Name','dec1_conv1')
 reluLayer('Name','dec1_relu1')
 convolution3dLayer(3,f,'Padding','same','Name','dec1_conv2')
 reluLayer('Name','dec1_relu2')
 convolution3dLayer(1,1,'Padding','same','Name','output')];
lgraph=layerGraph(layers);
lgraph=connectLayers(lgraph,'enc1_relu2','concat1/in2');
lgraph=connectLayers(lgraph,'enc2_relu2','concat2/in2');
lgraph=connectLayers(lgraph,'enc3_relu2','concat3/in2');
end
