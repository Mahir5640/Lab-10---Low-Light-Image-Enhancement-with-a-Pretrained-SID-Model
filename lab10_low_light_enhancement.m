%% Lab 10: Low-Light Image Enhancement with a Pretrained SID Model
clear; clc; close all;

lab10Folder = fileparts(mfilename('fullpath'));
imageFile = "Example_03.png";  % Use "Example_03.png" for the Moodle image.
imagePath = fullfile(lab10Folder, imageFile);

if ~isfile(imagePath)
    error('Missing %s. Upload it beside lab10_low_light_enhancement.m.', ...
        char(imageFile));
end

%% 1) Read and prepare the input image
[I, colorMap] = imread(imagePath);
if ~isempty(colorMap)
    I = ind2rgb(I, colorMap);
elseif size(I, 3) == 1
    I = repmat(I, 1, 1, 3);
end
I = im2single(imresize(I, [512 512]));

%% 2) Download and load the pretrained model
modelDir = fullfile(lab10Folder, 'sid_model');
modelFile = fullfile(modelDir, 'trainedLowLightCameraPipelineNet.mat');

if ~isfile(modelFile)
    if ~isfolder(modelDir)
        mkdir(modelDir);
    end

    modelURL = "https://ssd.mathworks.com/supportfiles/" + ...
        "vision/data/trainedLowLightCameraPipelineDlnetwork.zip";
    modelZip = fullfile(modelDir, 'trainedLowLightCameraPipelineDlnetwork.zip');

    fprintf('Downloading the pretrained SID model...\n');
    websave(modelZip, modelURL, weboptions('Timeout', 120));
    unzip(modelZip, modelDir);
end

modelData = load(modelFile, 'netTrained');
net = modelData.netTrained;

%% 3) Simulate low light with two noise levels
darkFactor = 0.03;
darkImage = I * darkFactor;
baselineVariance = 0.002;
modifiedVariance = 0.001;

rng(42);
baselineNoisy = imnoise(darkImage, 'gaussian', 0, baselineVariance);

rng(42);
modifiedNoisy = imnoise(darkImage, 'gaussian', 0, modifiedVariance);

%% 4) Run SID inference on both images
baselineEnhanced = enhanceWithSID(net, baselineNoisy);
modifiedEnhanced = enhanceWithSID(net, modifiedNoisy);

%% 5) Save the enhanced image and comparison figure
imwrite(modifiedEnhanced, fullfile(lab10Folder, 'enhanced_result.png'));

fig = figure('Color', 'w', 'Position', [100 100 1150 690]);

subplot(2,3,1);
imshow(I);
title('Original input');

subplot(2,3,2);
imshow(baselineNoisy);
title('Dark + noise, variance 0.002');

subplot(2,3,3);
imshow(baselineEnhanced);
title('SID output, baseline');

subplot(2,3,4);
imshow(I);
title('Same original input');

subplot(2,3,5);
imshow(modifiedNoisy);
title('Dark + noise, variance 0.001');

subplot(2,3,6);
imshow(modifiedEnhanced);
title('SID output, reduced input noise');

exportgraphics(fig, fullfile(lab10Folder, 'lab10_comparison.png'));

fprintf('Input used: %s\n', char(imageFile));
fprintf('Saved enhanced_result.png and lab10_comparison.png in:\n%s\n', ...
    lab10Folder);

function enhanced = enhanceWithSID(net, noisyRGB)
    % Approximate the four input channels using copies of grayscale.
    grayscale = rgb2gray(noisyRGB);
    fakeRAW = repmat(grayscale, [1 1 4]);
    networkInput = dlarray(fakeRAW, 'SSCB');

    prediction = predict(net, networkInput);
    rgb = squeeze(extractdata(prediction));
    enhanced = im2uint8(min(max(rgb, 0), 1));
end