%% DeepCAD-RT Denoising - Main Script
% Self-supervised 3D U-Net; odd/even frame interlacing; L1 + MSE loss.
% Requires Deep Learning Toolbox. Does not require Image Processing Toolbox.

clear; clc; close all;

%% USER SETTINGS
inputFile = 'C:\Users\SARAH\OneDrive\Documents\Sally\NSCI448\260202_LinmAppleFarn_SeizureExp_tad1_00Pre_20260202_164417_DMD1.tif';
outputFile = 'C:\Users\SARAH\OneDrive\Documents\Sally\NSCI448\DeepCAD_RT_output.tif';
checkpointFile = fullfile(fileparts(inputFile),'DeepCAD_RT_epoch_01.mat');

numEpochs = 0;                 % 0 = use checkpoint without retraining
learningRate = 1e-5;
beta1 = 0.5; beta2 = 0.999;
maxTrainingPatches = 100;
rng(1);

initialFeatureMaps = 16;
patchT = 150; patchY = 150; patchX = 150;
overlapFactor = 0.5;
gapT = floor(patchT*(1-overlapFactor));
gapY = floor(patchY*(1-overlapFactor));
gapX = floor(patchX*(1-overlapFactor));
networkPatchT = patchT+2;
networkPatchY = patchY+2;
networkPatchX = patchX+2;
scaleFactor = 1;

%% DEVICE
if canUseGPU
    executionEnvironment = "gpu"; disp("GPU detected. Using GPU.");
else
    executionEnvironment = "cpu"; disp("No GPU detected. Using CPU.");
end

%% READ TIFF STACK
disp("Reading TIFF stack...");
info = imfinfo(inputFile);
numFrames = numel(info);
imageHeight = info(1).Height; imageWidth = info(1).Width;
fprintf("Height: %d | Width: %d | Frames: %d\n",imageHeight,imageWidth,numFrames);
firstFrame = imread(inputFile,1);
originalClass = class(firstFrame);
fprintf("Original datatype: %s\n",originalClass);

rawStack = zeros(imageHeight,imageWidth,numFrames,'single');
for k=1:numFrames
    rawStack(:,:,k)=single(imread(inputFile,k));
    if mod(k,50)==0 || k==numFrames
        fprintf("Read frame %d / %d\n",k,numFrames);
    end
end

%% NORMALIZE
imageMean=mean(rawStack(:));
fprintf("Image mean = %.4f\n",imageMean);
data=(rawStack-imageMean)./scaleFactor;

%% TRAINING PATCH COORDINATES
trainingPatchT=patchT*2;
numY=floor((imageHeight-patchY)/gapY)+1;
numX=floor((imageWidth-patchX)/gapX)+1;
numTemporalGroups=max(2,ceil(maxTrainingPatches/(numY*numX)));
gapTrainT=max(floor((numFrames-trainingPatchT)/(numTemporalGroups-1)),1);
numT=floor((numFrames-trainingPatchT)/gapTrainT)+1;
coordinates=[];
for z=0:numT-1
    startZ=z*gapTrainT+1; endZ=startZ+trainingPatchT-1;
    if endZ>numFrames, continue; end
    for y=0:numY-1
        startY=y*gapY+1; endY=startY+patchY-1;
        for x=0:numX-1
            startX=x*gapX+1; endX=startX+patchX-1;
            coordinates=[coordinates;startZ endZ startY endY startX endX]; %#ok<AGROW>
        end
    end
end
fprintf("Total possible training patches: %d\n",size(coordinates,1));
if size(coordinates,1)>maxTrainingPatches
    coordinates=coordinates(randperm(size(coordinates,1),maxTrainingPatches),:);
end
fprintf("Training patches used: %d\n",size(coordinates,1));

%% LOAD CHECKPOINT
if ~exist(checkpointFile,'file')
    error("Checkpoint file not found: %s",checkpointFile);
end
checkpoint=load(checkpointFile,'net','epoch');
if ~isfield(checkpoint,'net') || ~isfield(checkpoint,'epoch')
    error("Checkpoint must contain variables named net and epoch.");
end
net=checkpoint.net;
fprintf("Loaded checkpoint epoch %d.\n",checkpoint.epoch);

%% OPTIONAL TRAINING
averageGrad=[]; averageSqGrad=[]; iteration=0;
for epoch=1:numEpochs
    order=randperm(size(coordinates,1)); epochLoss=0;
    for p=1:numel(order)
        iteration=iteration+1; c=coordinates(order(p),:);
        patch=data(c(3):c(4),c(5):c(6),c(1):c(2));
        inputPatch=patch(:,:,1:2:end);
        targetPatch=patch(:,:,2:2:end);
        if rand>0.5, temp=inputPatch; inputPatch=targetPatch; targetPatch=temp; end
        [inputPatch,targetPatch]=randomTransform3D(inputPatch,targetPatch,randi(8));
        inputPatch=padPatch3D(inputPatch,networkPatchY,networkPatchX,networkPatchT);
        targetPatch=padPatch3D(targetPatch,networkPatchY,networkPatchX,networkPatchT);
        inputPatch=reshape(inputPatch,[networkPatchY networkPatchX networkPatchT 1 1]);
        targetPatch=reshape(targetPatch,[networkPatchY networkPatchX networkPatchT 1 1]);
        dlX=dlarray(inputPatch,'SSSCB'); dlY=dlarray(targetPatch,'SSSCB');
        if executionEnvironment=="gpu", dlX=gpuArray(dlX); dlY=gpuArray(dlY); end
        [loss,gradients]=dlfeval(@modelGradients,net,dlX,dlY);
        [net,averageGrad,averageSqGrad]=adamupdate(net,gradients,averageGrad,averageSqGrad,iteration,learningRate,beta1,beta2);
        epochLoss=epochLoss+double(gather(extractdata(loss)));
        if mod(p,10)==0, fprintf("Epoch %d patch %d/%d loss %.6f\n",epoch,p,numel(order),epochLoss/p); end
    end
    checkpointName=fullfile(fileparts(outputFile),sprintf("DeepCAD_RT_epoch_%02d.mat",epoch));
    save(checkpointName,'net','epoch');
end

%% INFERENCE
[H,W,T]=size(data);
numY_test=ceil((H-patchY)/gapY)+1;
numX_test=ceil((W-patchX)/gapX)+1;
numT_test=ceil((T-patchT)/gapT)+1;
denoised=zeros(H,W,T,'single'); weights=zeros(H,W,T,'single');
totalPatches=numY_test*numX_test*numT_test; patchCounter=0;

for tz=1:numT_test
    startT=(tz-1)*gapT+1; endT=startT+patchT-1;
    if endT>T, endT=T; startT=T-patchT+1; end
    for yy=1:numY_test
        startY=(yy-1)*gapY+1; endY=startY+patchY-1;
        if endY>H, endY=H; startY=H-patchY+1; end
        for xx=1:numX_test
            startX=(xx-1)*gapX+1; endX=startX+patchX-1;
            if endX>W, endX=W; startX=W-patchX+1; end
            patchCounter=patchCounter+1;
            fprintf("Denoising patch %d / %d\n",patchCounter,totalPatches);
            inputPatch=data(startY:endY,startX:endX,startT:endT);
            inputPatch=padPatch3D(inputPatch,networkPatchY,networkPatchX,networkPatchT);
            inputPatch=reshape(inputPatch,[networkPatchY networkPatchX networkPatchT 1 1]);
            dlX=dlarray(inputPatch,'SSSCB');
            if executionEnvironment=="gpu", dlX=gpuArray(dlX); end
            dlOutput=predict(net,dlX);
            outputPatch=squeeze(gather(extractdata(dlOutput)));
            outputPatch=outputPatch(2:patchY+1,2:patchX+1,2:patchT+1)+imageMean;
            denoised(startY:endY,startX:endX,startT:endT)=denoised(startY:endY,startX:endX,startT:endT)+outputPatch;
            weights(startY:endY,startX:endX,startT:endT)=weights(startY:endY,startX:endX,startT:endT)+1;
        end
    end
end
denoised=denoised./max(weights,1);

%% CONVERT TO ORIGINAL DATA TYPE
switch originalClass
    case 'int16'
        denoised=int16(min(max(round(denoised),double(intmin('int16'))),double(intmax('int16'))));
    case 'uint16'
        denoised=uint16(min(max(round(denoised),0),double(intmax('uint16'))));
    case 'single'
        denoised=single(denoised);
    otherwise
        error("Unsupported datatype for TIFF export: %s",originalClass);
end

%% WRITE MULTI-PAGE TIFF WITH MATCHING SAMPLE FORMAT
if exist(outputFile,'file'), delete(outputFile); end
tags.ImageLength=H; tags.ImageWidth=W; tags.Photometric=Tiff.Photometric.MinIsBlack;
tags.SamplesPerPixel=1; tags.PlanarConfiguration=Tiff.PlanarConfiguration.Chunky;
tags.Compression=Tiff.Compression.None; tags.Software='MATLAB DeepCAD-RT';
if strcmp(originalClass,'int16')
    tags.BitsPerSample=16; tags.SampleFormat=Tiff.SampleFormat.Int;
elseif strcmp(originalClass,'uint16')
    tags.BitsPerSample=16; tags.SampleFormat=Tiff.SampleFormat.UInt;
else
    tags.BitsPerSample=32; tags.SampleFormat=Tiff.SampleFormat.IEEEFP;
end

t=Tiff(outputFile,'w');
try
    for k=1:T
        t.setTag(tags); t.write(denoised(:,:,k));
        if k<T, t.writeDirectory(); end
        if mod(k,50)==0 || k==T, fprintf("Saved frame %d / %d\n",k,T); end
    end
    t.close();
catch ME
    t.close(); rethrow(ME);
end

%% VERIFY OUTPUT
outInfo=imfinfo(outputFile);
fprintf("Input frames: %d | Output frames: %d\n",numFrames,numel(outInfo));
fprintf("Output size: %.2f MB\n",dir(outputFile).bytes/1024^2);
if numel(outInfo)~=numFrames, error("Output TIFF frame count mismatch."); end
disp("DeepCAD-RT processing complete.");
