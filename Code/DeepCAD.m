%% ================================================================
%                    DeepCAD-RT Denoising
%              MATLAB implementation based on
%              the provided DeepCAD-RT PyTorch code
%
%  Self-supervised 3D U-Net
%  Odd/even frame interlacing
%  L1 + MSE loss
%
%  Requires:
%       Deep Learning Toolbox
%
%  Does NOT require:
%       Image Processing Toolbox
%% ================================================================

clear;
clc;
close all;

%% ================================================================
%                         USER SETTINGS
%% ================================================================

% -------------------- INPUT / OUTPUT -----------------------------

% Input TIFF
inputFile = 'C:\Users\SARAH\OneDrive\Documents\Sally\NSCI448\260202_LinmAppleFarn_SeizureExp_tad1_00Pre_20260202_164417_DMD1.tif';

% Output TIFF
outputFile = 'C:\Users\SARAH\OneDrive\Documents\Sally\NSCI448\DeepCAD_RT_output.tif';

% Existing trained checkpoint (stored beside the input TIFF)
checkpointFile = fullfile(fileparts(inputFile), 'DeepCAD_RT_epoch_01.mat');


% -------------------- TRAINING SETTINGS --------------------------

% Set to zero to use the existing checkpoint without retraining
numEpochs = 0;
% Learning rate
learningRate = 1e-5;

% Adam parameters
beta1 = 0.5;
beta2 = 0.999;

% Number of training patches
maxTrainingPatches = 100;

% Random seed
rng(1);


% -------------------- NETWORK SETTINGS ----------------------------

% Same initial number of feature maps as DeepCAD-RT
initialFeatureMaps = 16;

% Four U-Net levels
numLevels = 4;


% -------------------- PATCH SETTINGS ------------------------------

patchT = 150;
patchY = 150;
patchX = 150;

% 50% overlap
overlapFactor = 0.5;

gapT = floor(patchT * (1 - overlapFactor));
gapY = floor(patchY * (1 - overlapFactor));
gapX = floor(patchX * (1 - overlapFactor));


% -----------------------------------------------------------------
% MATLAB U-Net compatibility
%
% Original 150-pixel patch:
%
%       150 -> 75 -> 37 -> 18
%
% causes a mismatch during decoder upsampling.
%
% We therefore use:
%
%       152 -> 76 -> 38 -> 19
%       19  -> 38 -> 76 -> 152
%
% The 152-pixel network output is cropped back to 150 pixels.
% -----------------------------------------------------------------

networkPatchT = patchT + 2;
networkPatchY = patchY + 2;
networkPatchX = patchX + 2;


% -------------------- DATA SETTINGS -------------------------------

scaleFactor = 1;


%% ================================================================
%                         DEVICE
%% ================================================================

if canUseGPU

    executionEnvironment = "gpu";

    disp("GPU detected. Using GPU.");

else

    executionEnvironment = "cpu";

    disp("No GPU detected. Using CPU for inference.");

end


%% ================================================================
%                       READ TIFF STACK
%% ================================================================

disp(" ");
disp("Reading TIFF stack...");

info = imfinfo(inputFile);

numFrames = numel(info);

imageHeight = info(1).Height;
imageWidth = info(1).Width;

fprintf("Height : %d\n",imageHeight);
fprintf("Width  : %d\n",imageWidth);
fprintf("Frames : %d\n",numFrames);


% Read first frame to determine datatype
firstFrame = imread(inputFile,1);

originalClass = class(firstFrame);

fprintf("Original datatype: %s\n",originalClass);


% Allocate stack
rawStack = zeros( ...
    imageHeight, ...
    imageWidth, ...
    numFrames, ...
    'single');


for k = 1:numFrames

    rawStack(:,:,k) = single(imread(inputFile,k));

    if mod(k,50) == 0

        fprintf( ...
            "Read frame %d / %d\n", ...
            k,numFrames);

    end

end


disp("Finished reading TIFF stack.");


%% ================================================================
%                     NORMALIZE DATA
%% ================================================================

% Convert to floating point and subtract image mean.

imageMean = mean(rawStack(:));

fprintf("Image mean = %.4f\n",imageMean);

data = rawStack - imageMean;

data = data ./ scaleFactor;


%% ================================================================
%                CREATE TRAINING PATCH COORDINATES
%% ================================================================

disp(" ");
disp("Creating training patches...");


% Training uses two interlaced sets of frames.
%
% Raw patch:
%       300 frames
%
% Input:
%       frames 1,3,5,...
%
% Target:
%       frames 2,4,6,...

trainingPatchT = patchT * 2;


% Number of spatial patches

numY = floor( ...
    (imageHeight - patchY) / gapY) + 1;

numX = floor( ...
    (imageWidth - patchX) / gapX) + 1;


% Temporal spacing

numTemporalGroups = max( ...
    2, ...
    ceil(maxTrainingPatches / (numY * numX)));


gapTrainT = floor( ...
    (numFrames - trainingPatchT) / ...
    (numTemporalGroups - 1));


gapTrainT = max(gapTrainT,1);


numT = floor( ...
    (numFrames - trainingPatchT) / ...
    gapTrainT) + 1;


fprintf("Spatial patches Y : %d\n",numY);
fprintf("Spatial patches X : %d\n",numX);
fprintf("Temporal patches  : %d\n",numT);


%% ================================================================
%                   GENERATE PATCH COORDINATES
%% ================================================================

coordinates = [];

for z = 0:(numT-1)

    startZ = z * gapTrainT + 1;

    endZ = startZ + trainingPatchT - 1;

    if endZ > numFrames
        continue;
    end


    for y = 0:(numY-1)

        startY = y * gapY + 1;

        endY = startY + patchY - 1;


        for x = 0:(numX-1)

            startX = x * gapX + 1;

            endX = startX + patchX - 1;


            coordinates = [ ...
                coordinates; ...
                startZ endZ ...
                startY endY ...
                startX endX];

        end

    end

end


fprintf( ...
    "Total possible training patches: %d\n", ...
    size(coordinates,1));


%% ================================================================
%                 LIMIT TRAINING PATCHES
%% ================================================================

if size(coordinates,1) > maxTrainingPatches

    randomOrder = randperm( ...
        size(coordinates,1), ...
        maxTrainingPatches);

    coordinates = coordinates(randomOrder,:);

end


fprintf( ...
    "Training patches used: %d\n", ...
    size(coordinates,1));


%% ================================================================
%                  LOAD TRAINED DEEPCAD MODEL
%% ================================================================

disp(" ");
disp("Loading trained DeepCAD model...");

if ~exist(checkpointFile, 'file')
    error("Checkpoint file not found: %s", checkpointFile);
end

checkpoint = load(checkpointFile, 'net', 'epoch');

net = checkpoint.net;

fprintf("Successfully loaded epoch %d.\n", checkpoint.epoch);


%% ================================================================
%                       ADAM STATE
%% ================================================================

averageGrad = [];
averageSqGrad = [];

iteration = 0;


%% ================================================================
%                       TRAINING LOOP
%% ================================================================

disp(" ");
disp("================================================");
disp("              STARTING TRAINING");
disp("================================================");


for epoch = 1:numEpochs

    fprintf( ...
        "\nEpoch %d / %d\n", ...
        epoch,numEpochs);


    % Randomize training order
    order = randperm(size(coordinates,1));

    epochLoss = 0;


    for p = 1:length(order)

        iteration = iteration + 1;


        %% ---------------------------------------------------------
        % Get patch coordinates
        %% ---------------------------------------------------------

        c = coordinates(order(p),:);

        z1 = c(1);
        z2 = c(2);

        y1 = c(3);
        y2 = c(4);

        x1 = c(5);
        x2 = c(6);


        %% ---------------------------------------------------------
        % Extract 300-frame patch
        %% ---------------------------------------------------------

        patch = data( ...
            y1:y2, ...
            x1:x2, ...
            z1:z2);


        %% ---------------------------------------------------------
        % Self-supervised interlacing
        %% ---------------------------------------------------------

        inputPatch = patch(:,:,1:2:end);

        targetPatch = patch(:,:,2:2:end);


        %% ---------------------------------------------------------
        % Randomly swap input and target
        %% ---------------------------------------------------------

        if rand > 0.5

            temp = inputPatch;

            inputPatch = targetPatch;

            targetPatch = temp;

        end


        %% ---------------------------------------------------------
        % Random spatial transformation
        %% ---------------------------------------------------------

        transformID = randi(8);

        [inputPatch,targetPatch] = ...
            randomTransform3D( ...
                inputPatch, ...
                targetPatch, ...
                transformID);


        %% ---------------------------------------------------------
        % Pad 150 x 150 x 150 -> 152 x 152 x 152
        %% ---------------------------------------------------------

        inputPatch = padPatch3D( ...
            inputPatch, ...
            networkPatchY, ...
            networkPatchX, ...
            networkPatchT);


        targetPatch = padPatch3D( ...
            targetPatch, ...
            networkPatchY, ...
            networkPatchX, ...
            networkPatchT);


        %% ---------------------------------------------------------
        % Convert to dlarray
        %
        % S S S C B
        %% ---------------------------------------------------------

        inputPatch = reshape( ...
            inputPatch, ...
            [networkPatchY ...
             networkPatchX ...
             networkPatchT ...
             1 ...
             1]);


        targetPatch = reshape( ...
            targetPatch, ...
            [networkPatchY ...
             networkPatchX ...
             networkPatchT ...
             1 ...
             1]);


        dlX = dlarray( ...
            inputPatch, ...
            'SSSCB');


        dlY = dlarray( ...
            targetPatch, ...
            'SSSCB');


        if executionEnvironment == "gpu"

            dlX = gpuArray(dlX);
            dlY = gpuArray(dlY);

        end


        %% ---------------------------------------------------------
        % Calculate gradients
        %% ---------------------------------------------------------

        [loss,gradients] = dlfeval( ...
            @modelGradients, ...
            net, ...
            dlX, ...
            dlY);


        %% ---------------------------------------------------------
        % Adam update
        %% ---------------------------------------------------------

        [net,averageGrad,averageSqGrad] = ...
            adamupdate( ...
                net, ...
                gradients, ...
                averageGrad, ...
                averageSqGrad, ...
                iteration, ...
                learningRate, ...
                beta1, ...
                beta2);


        epochLoss = epochLoss + ...
            double(gather(extractdata(loss)));


        if mod(p,10) == 0

            fprintf( ...
                "Patch %d / %d | Loss = %.6f\n", ...
                p, ...
                length(order), ...
                epochLoss / p);

        end

    end


    fprintf( ...
        "Epoch %d finished. Mean loss = %.6f\n", ...
        epoch, ...
        epochLoss / length(order));


    %% -------------------------------------------------------------
    % Save checkpoint
    %% -------------------------------------------------------------

    checkpointName = fullfile( ...
        fileparts(outputFile), ...
        sprintf( ...
            "DeepCAD_RT_epoch_%02d.mat", ...
            epoch));


    save( ...
        checkpointName, ...
        'net', ...
        'epoch');


    fprintf( ...
        "Saved %s\n", ...
        checkpointName);

end


%% ================================================================
%                     DENOISING / INFERENCE
%% ================================================================

disp(" ");
disp("================================================");
disp("             STARTING INFERENCE");
disp("================================================");


[H,W,T] = size(data);


%% ================================================================
%              NUMBER OF OVERLAPPING PATCHES
%% ================================================================

numY_test = ceil( ...
    (H - patchY) / gapY) + 1;

numX_test = ceil( ...
    (W - patchX) / gapX) + 1;

numT_test = ceil( ...
    (T - patchT) / gapT) + 1;


fprintf( ...
    "Inference patches Y : %d\n", ...
    numY_test);

fprintf( ...
    "Inference patches X : %d\n", ...
    numX_test);

fprintf( ...
    "Inference patches T : %d\n", ...
    numT_test);


%% ================================================================
%              OUTPUT + WEIGHT ACCUMULATION
%% ================================================================

denoised = zeros( ...
    H,W,T, ...
    'single');


weights = zeros( ...
    H,W,T, ...
    'single');


%% ================================================================
%                     PATCH INFERENCE
%% ================================================================

patchCounter = 0;

totalPatches = ...
    numY_test * ...
    numX_test * ...
    numT_test;


for tz = 1:numT_test


    %% -------------------------------------------------------------
    % Temporal start
    %% -------------------------------------------------------------

    startT = ...
        (tz-1)*gapT + 1;

    endT = ...
        startT + patchT - 1;


    % Shift final patch to end exactly at stack boundary

    if endT > T

        endT = T;

        startT = ...
            T - patchT + 1;

    end


    for yy = 1:numY_test


        %% ---------------------------------------------------------
        % Y start
        %% ---------------------------------------------------------

        startY = ...
            (yy-1)*gapY + 1;

        endY = ...
            startY + patchY - 1;


        if endY > H

            endY = H;

            startY = ...
                H - patchY + 1;

        end


        for xx = 1:numX_test


            %% -----------------------------------------------------
            % X start
            %% -----------------------------------------------------

            startX = ...
                (xx-1)*gapX + 1;

            endX = ...
                startX + patchX - 1;


            if endX > W

                endX = W;

                startX = ...
                    W - patchX + 1;

            end


            patchCounter = patchCounter + 1;


            fprintf( ...
                "Denoising patch %d / %d\n", ...
                patchCounter, ...
                totalPatches);


            %% -----------------------------------------------------
            % Extract 150 x 150 x 150 patch
            %% -----------------------------------------------------

            inputPatch = data( ...
                startY:endY, ...
                startX:endX, ...
                startT:endT);


            %% -----------------------------------------------------
            % Pad to 152 x 152 x 152
            %% -----------------------------------------------------

            inputPatch = padPatch3D( ...
                inputPatch, ...
                networkPatchY, ...
                networkPatchX, ...
                networkPatchT);


            %% -----------------------------------------------------
            % Convert to network input
            %% -----------------------------------------------------

            inputPatch = reshape( ...
                inputPatch, ...
                [networkPatchY ...
                 networkPatchX ...
                 networkPatchT ...
                 1 ...
                 1]);


            dlX = dlarray( ...
                inputPatch, ...
                'SSSCB');


            if executionEnvironment == "gpu"

                dlX = gpuArray(dlX);

            end


            %% -----------------------------------------------------
            % Forward pass
            %% -----------------------------------------------------

            dlOutput = predict( ...
                net, ...
                dlX);


            outputPatch = gather( ...
                extractdata(dlOutput));


            outputPatch = squeeze(outputPatch);


            %% -----------------------------------------------------
            % Crop 152 -> 150
            %% -----------------------------------------------------

            outputPatch = outputPatch( ...
                2:patchY+1, ...
                2:patchX+1, ...
                2:patchT+1);


            %% -----------------------------------------------------
            % Add image mean
            %% -----------------------------------------------------

            outputPatch = ...
                outputPatch + imageMean;


            %% -----------------------------------------------------
            % Stitch into full stack
            %% -----------------------------------------------------

            denoised( ...
                startY:endY, ...
                startX:endX, ...
                startT:endT) = ...
                denoised( ...
                startY:endY, ...
                startX:endX, ...
                startT:endT) + ...
                outputPatch;


            weights( ...
                startY:endY, ...
                startX:endX, ...
                startT:endT) = ...
                weights( ...
                startY:endY, ...
                startX:endX, ...
                startT:endT) + 1;

        end

    end

end


%% ================================================================
%                     NORMALIZE OVERLAPS
%% ================================================================

denoised = ...
    denoised ./ max(weights,1);


%% ================================================================
%                    CONVERT BACK TO ORIGINAL TYPE
%% ================================================================

switch originalClass


    case 'int16'

        denoised = round(denoised);


        denoised( ...
            denoised > double(intmax('int16'))) = ...
            double(intmax('int16'));


        denoised( ...
            denoised < double(intmin('int16'))) = ...
            double(intmin('int16'));


        denoised = int16(denoised);


    case 'uint16'

        denoised = round(denoised);


        denoised( ...
            denoised < 0) = 0;


        denoised( ...
            denoised > double(intmax('uint16'))) = ...
            double(intmax('uint16'));


        denoised = uint16(denoised);


    case 'single'

        denoised = single(denoised);


    case 'double'

        denoised = double(denoised);


    otherwise

        error( ...
            "Unsupported original datatype: %s", ...
            originalClass);

end



%% ================================================================
%                       SAVE TIFF
%% ================================================================

disp(" ");
disp("Saving denoised TIFF...");

% Delete existing output file
if exist(outputFile, 'file')
    delete(outputFile);
end

% Set TIFF tags for signed 16-bit grayscale images
tagstruct.ImageLength = size(denoised, 1);
tagstruct.ImageWidth = size(denoised, 2);
tagstruct.Photometric = Tiff.Photometric.MinIsBlack;
tagstruct.BitsPerSample = 16;
tagstruct.SamplesPerPixel = 1;
tagstruct.SampleFormat = Tiff.SampleFormat.Int;
tagstruct.PlanarConfiguration = Tiff.PlanarConfiguration.Chunky;
tagstruct.Compression = Tiff.Compression.None;

% Create TIFF file
t = Tiff(outputFile, 'w');

try

    for k = 1:T

        % Set tags for each TIFF page
        t.setTag(tagstruct);

        % Write current frame
        t.write(denoised(:,:,k));

        % Create next page
        if k < T
            t.writeDirectory();
        end

        if mod(k,50) == 0 || k == T
            fprintf("Saved frame %d / %d\n", k, T);
        end

    end

    t.close();

catch ME

    t.close();
    rethrow(ME);

end

disp(" ");
disp("================================================");
disp("              DEEPCAD-RT COMPLETE");
disp("================================================");

fprintf("Output:\n%s\n", outputFile);

disp("================================================");
disp("              DEEPCAD-RT COMPLETE");
disp("================================================");

fprintf( ...
    "Output:\n%s\n", ...
    outputFile);


%% ================================================================
%                     LOCAL FUNCTIONS
%% ================================================================


function lgraph = createDeepCAD3DUNet( ...
    initialFeatureMaps, ...
    networkPatchT, ...
    networkPatchY, ...
    networkPatchX)

% ================================================================
% Create the 3D U-Net.
%
% Feature maps:
%
%       16
%       32
%       64
%       128
%
% Network input:
%
%       152 x 152 x 152
%
% Dimensions:
%
%       152 -> 76 -> 38 -> 19
%       19  -> 38 -> 76 -> 152
% ================================================================


layers = [


    %% ------------------------------------------------------------
    % Input
    %% ------------------------------------------------------------

    image3dInputLayer( ...
        [networkPatchY ...
         networkPatchX ...
         networkPatchT ...
         1], ...
        'Normalization','none', ...
        'Name','input')


    %% ------------------------------------------------------------
    % Encoder 1
    %% ------------------------------------------------------------

    convolution3dLayer( ...
        3, ...
        16, ...
        'Padding','same', ...
        'Name','enc1_conv1')

    reluLayer( ...
        'Name','enc1_relu1')


    convolution3dLayer( ...
        3, ...
        16, ...
        'Padding','same', ...
        'Name','enc1_conv2')

    reluLayer( ...
        'Name','enc1_relu2')


    %% ------------------------------------------------------------
    % Encoder 2
    %% ------------------------------------------------------------

    maxPooling3dLayer( ...
        2, ...
        'Stride',2, ...
        'Name','pool1')


    convolution3dLayer( ...
        3, ...
        32, ...
        'Padding','same', ...
        'Name','enc2_conv1')

    reluLayer( ...
        'Name','enc2_relu1')


    convolution3dLayer( ...
        3, ...
        32, ...
        'Padding','same', ...
        'Name','enc2_conv2')

    reluLayer( ...
        'Name','enc2_relu2')


    %% ------------------------------------------------------------
    % Encoder 3
    %% ------------------------------------------------------------

    maxPooling3dLayer( ...
        2, ...
        'Stride',2, ...
        'Name','pool2')


    convolution3dLayer( ...
        3, ...
        64, ...
        'Padding','same', ...
        'Name','enc3_conv1')

    reluLayer( ...
        'Name','enc3_relu1')


    convolution3dLayer( ...
        3, ...
        64, ...
        'Padding','same', ...
        'Name','enc3_conv2')

    reluLayer( ...
        'Name','enc3_relu2')


    %% ------------------------------------------------------------
    % Encoder 4
    %% ------------------------------------------------------------

    maxPooling3dLayer( ...
        2, ...
        'Stride',2, ...
        'Name','pool3')


    convolution3dLayer( ...
        3, ...
        128, ...
        'Padding','same', ...
        'Name','enc4_conv1')

    reluLayer( ...
        'Name','enc4_relu1')


    convolution3dLayer( ...
        3, ...
        128, ...
        'Padding','same', ...
        'Name','enc4_conv2')

    reluLayer( ...
        'Name','enc4_relu2')


    %% ------------------------------------------------------------
    % Decoder 3
    %% ------------------------------------------------------------

    transposedConv3dLayer( ...
        2, ...
        64, ...
        'Stride',2, ...
        'Cropping','same', ...
        'Name','up3')


    depthConcatenationLayer( ...
        2, ...
        'Name','concat3')


    convolution3dLayer( ...
        3, ...
        64, ...
        'Padding','same', ...
        'Name','dec3_conv1')

    reluLayer( ...
        'Name','dec3_relu1')


    convolution3dLayer( ...
        3, ...
        64, ...
        'Padding','same', ...
        'Name','dec3_conv2')

    reluLayer( ...
        'Name','dec3_relu2')


    %% ------------------------------------------------------------
    % Decoder 2
    %% ------------------------------------------------------------

    transposedConv3dLayer( ...
        2, ...
        32, ...
        'Stride',2, ...
        'Cropping','same', ...
        'Name','up2')


    depthConcatenationLayer( ...
        2, ...
        'Name','concat2')


    convolution3dLayer( ...
        3, ...
        32, ...
        'Padding','same', ...
        'Name','dec2_conv1')

    reluLayer( ...
        'Name','dec2_relu1')


    convolution3dLayer( ...
        3, ...
        32, ...
        'Padding','same', ...
        'Name','dec2_conv2')

    reluLayer( ...
        'Name','dec2_relu2')


    %% ------------------------------------------------------------
    % Decoder 1
    %% ------------------------------------------------------------

    transposedConv3dLayer( ...
        2, ...
        16, ...
        'Stride',2, ...
        'Cropping','same', ...
        'Name','up1')


    depthConcatenationLayer( ...
        2, ...
        'Name','concat1')


    convolution3dLayer( ...
        3, ...
        16, ...
        'Padding','same', ...
        'Name','dec1_conv1')

    reluLayer( ...
        'Name','dec1_relu1')


    convolution3dLayer( ...
        3, ...
        16, ...
        'Padding','same', ...
        'Name','dec1_conv2')

    reluLayer( ...
        'Name','dec1_relu2')


    %% ------------------------------------------------------------
    % Output
    %% ------------------------------------------------------------

    convolution3dLayer( ...
        1, ...
        1, ...
        'Padding','same', ...
        'Name','output')

];


lgraph = layerGraph(layers);


%% ---------------------------------------------------------------
% Skip connections
%% ---------------------------------------------------------------

lgraph = connectLayers( ...
    lgraph, ...
    'enc1_relu2', ...
    'concat1/in2');


lgraph = connectLayers( ...
    lgraph, ...
    'enc2_relu2', ...
    'concat2/in2');


lgraph = connectLayers( ...
    lgraph, ...
    'enc3_relu2', ...
    'concat3/in2');


end


%% ================================================================
%                     MODEL GRADIENTS
%% ================================================================

function [loss,gradients] = ...
    modelGradients(net,dlX,dlY)


% Forward pass

dlYPred = forward( ...
    net, ...
    dlX);


%% ---------------------------------------------------------------
% L1 loss
%% ---------------------------------------------------------------

l1Loss = mean( ...
    abs(dlYPred - dlY), ...
    'all');


%% ---------------------------------------------------------------
% MSE loss
%% ---------------------------------------------------------------

mseLoss = mean( ...
    (dlYPred - dlY).^2, ...
    'all');


%% ---------------------------------------------------------------
% Combined loss
%% ---------------------------------------------------------------

loss = ...
    0.5*l1Loss + ...
    0.5*mseLoss;


%% ---------------------------------------------------------------
% Gradients
%% ---------------------------------------------------------------

gradients = ...
    dlgradient( ...
        loss, ...
        net.Learnables);


end


%% ================================================================
%                    RANDOM TRANSFORMATION
%% ================================================================

function [inputPatch,targetPatch] = ...
    randomTransform3D( ...
        inputPatch, ...
        targetPatch, ...
        transformID)


% ================================================================
% Apply the same spatial transformation to input and target.
%
% IMPORTANT:
%
% Older MATLAB versions do not support:
%
%       rot90(A,k,[1 2])
%
% Therefore the rotation is performed independently on every
% Y-X frame using the rotateXY() helper function below.
% ================================================================


switch transformID


    case 1

        % ---------------------------------------------------------
        % No transformation
        % ---------------------------------------------------------


    case 2

        % ---------------------------------------------------------
        % 90 degree rotation
        % ---------------------------------------------------------

        inputPatch = ...
            rotateXY( ...
                inputPatch, ...
                1);

        targetPatch = ...
            rotateXY( ...
                targetPatch, ...
                1);


    case 3

        % ---------------------------------------------------------
        % 180 degree rotation
        % ---------------------------------------------------------

        inputPatch = ...
            rotateXY( ...
                inputPatch, ...
                2);

        targetPatch = ...
            rotateXY( ...
                targetPatch, ...
                2);


    case 4

        % ---------------------------------------------------------
        % 270 degree rotation
        % ---------------------------------------------------------

        inputPatch = ...
            rotateXY( ...
                inputPatch, ...
                3);

        targetPatch = ...
            rotateXY( ...
                targetPatch, ...
                3);


    case 5

        % ---------------------------------------------------------
        % Horizontal flip
        % ---------------------------------------------------------

        inputPatch = ...
            flip( ...
                inputPatch, ...
                2);

        targetPatch = ...
            flip( ...
                targetPatch, ...
                2);


    case 6

        % ---------------------------------------------------------
        % Flip + 90 degree rotation
        % ---------------------------------------------------------

        inputPatch = ...
            rotateXY( ...
                flip(inputPatch,2), ...
                1);

        targetPatch = ...
            rotateXY( ...
                flip(targetPatch,2), ...
                1);


    case 7

        % ---------------------------------------------------------
        % Flip + 180 degree rotation
        % ---------------------------------------------------------

        inputPatch = ...
            rotateXY( ...
                flip(inputPatch,2), ...
                2);

        targetPatch = ...
            rotateXY( ...
                flip(targetPatch,2), ...
                2);


    case 8

        % ---------------------------------------------------------
        % Flip + 270 degree rotation
        % ---------------------------------------------------------

        inputPatch = ...
            rotateXY( ...
                flip(inputPatch,2), ...
                3);

        targetPatch = ...
            rotateXY( ...
                flip(targetPatch,2), ...
                3);

end


end


%% ================================================================
%                ROTATE X-Y PLANES OF 3D PATCH
%% ================================================================

function output = rotateXY(input,k)

% ================================================================
% Input:
%
%       Y x X x T
%
% Each temporal frame is rotated in the Y-X plane.
%
% The temporal dimension is unchanged.
% ================================================================


[H,W,T] = size(input);


% For 90/270 rotations the first two dimensions swap.

if mod(k,2) == 1

    output = zeros( ...
        W, ...
        H, ...
        T, ...
        'like', ...
        input);

else

    output = zeros( ...
        H, ...
        W, ...
        T, ...
        'like', ...
        input);

end


for t = 1:T

    output(:,:,t) = ...
        rot90( ...
            input(:,:,t), ...
            k);

end


end


%% ================================================================
%                       PAD 3D PATCH
%% ================================================================

function paddedPatch = ...
    padPatch3D( ...
        patch, ...
        targetY, ...
        targetX, ...
        targetT)


% ================================================================
% Pads a 3D patch symmetrically.
%
% Example:
%
%       150 -> 152
%
% gives:
%
%       1 voxel before
%       150 original voxels
%       1 voxel after
% ================================================================


[currentY,currentX,currentT] = ...
    size(patch);


padY = targetY - currentY;
padX = targetX - currentX;
padT = targetT - currentT;


if padY < 0 || ...
   padX < 0 || ...
   padT < 0

    error( ...
        "Target patch size must be >= input patch size.");

end


padY_before = floor(padY/2);
padY_after = ceil(padY/2);


padX_before = floor(padX/2);
padX_after = ceil(padX/2);


padT_before = floor(padT/2);
padT_after = ceil(padT/2);


paddedPatch = zeros( ...
    targetY, ...
    targetX, ...
    targetT, ...
    'like', ...
    patch);


paddedPatch( ...
    padY_before+1 : ...
        padY_before+currentY, ...
    padX_before+1 : ...
        padX_before+currentX, ...
    padT_before+1 : ...
        padT_before+currentT) = ...
    patch;


end