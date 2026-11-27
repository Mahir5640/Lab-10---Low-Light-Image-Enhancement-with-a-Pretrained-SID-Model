# Lab 10 — Low-Light Image Enhancement with a Pretrained SID Model

**Mahir Foysol Chowdhury**  
Mathematical Algorithms (DSP) — Image Processing Labs

## Input and method

I used `[my.jpg or Example_03.png]` as the input image. The script
resizes the image to 512 × 512 pixels, multiplies the pixel values
by 0.03 to simulate a darker exposure, and adds Gaussian noise.
It uses a pretrained SID network to generate an RGB output.
The model downloads on the first run and is reused afterward.

## Change I tested

I reduced the Gaussian noise variance from 0.002 to 0.001.
I kept the photo, darkness factor, random seed, and trained model
the same so I could compare how the network responds to a less noisy
input.

## Results

The top row shows the baseline run. The bottom row shows the run
with reduced input noise.

![Original, simulated low light, and SID output at both noise levels](lab10_comparison.png)

![Enhanced output from the modified run](enhanced_result.png)

**Observation:** [Choose one visible edge, textured area, or flat region.
Describe what changed between the two enhanced outputs. If they look
similar in that area, say so.]

## Limitation

The original SID workflow uses packed camera RAW data. In this lab,
the four input channels are copies of a grayscale image. This
approximation can produce color shifts or brightness changes,
and the comparison shows how the model behaves on simulated input.
