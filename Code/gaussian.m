clear; clc;

%% File paths

inputFile = "C:\Users\SARAH\OneDrive\Documents\Sally\NSCI448\DC_260202_LinmAppleFarn_SeizureExp_tad1_00Pre_20260202_164417_DMD1.tif";

outputFile = 'C:\Users\SARAH\OneDrive\Documents\Sally\NSCI448\DC_G_260202_LinmAppleFarn_SeizureExp_tad1_00Pre_20260202_164417_DMD1.tif';

%% Gaussian filter settings

sigma = 1.5; kernelSize = 4;

%% Create Gaussian kernel

halfSize = floor(kernelSize / 2); [x, y] = meshgrid(-halfSize:halfSize, -halfSize:halfSize);

gaussianKernel = exp(-(x.^2 + y.^2) / (2 * sigma^2)); gaussianKernel = gaussianKernel / sum(gaussianKernel(:));

%% Read TIFF information

info = imfinfo(inputFile); numSlices = numel(info);

fprintf('Number of slices: %d\n', numSlices); fprintf('Image size: %d x %d\n', info(1).Height, info(1).Width);

%% Process TIFF stack

t = Tiff(outputFile, 'w');

try

    for i = 1:numSlices

        % Read slice img = imread(inputFile, i);

        % Convert to double for filtering imgDouble = double(img);

        % Apply Gaussian filter filtered = conv2(imgDouble, gaussianKernel, 'same');

        % Convert back to signed 16-bit integer filtered = int16(round(filtered));

        % Configure TIFF tags tags.ImageLength = size(filtered, 1); tags.ImageWidth = size(filtered, 2); tags.Photometric = Tiff.Photometric.MinIsBlack; tags.BitsPerSample = 16; tags.SamplesPerPixel = 1; tags.SampleFormat = Tiff.SampleFormat.Int; tags.PlanarConfiguration = Tiff.PlanarConfiguration.Chunky; tags.Compression = Tiff.Compression.None; tags.Software = 'MATLAB';

        % Write slice t.setTag(tags); t.write(filtered);

        fprintf('Processed slice %d / %d\n', i, numSlices);

        % Start next TIFF page if i < numSlices t.writeDirectory(); end

    end

    t.close();

catch ME

    t.close(); rethrow(ME);

end

fprintf('\nGaussian filtering complete!\n'); fprintf('Output saved to:\n%s\n', outputFile);