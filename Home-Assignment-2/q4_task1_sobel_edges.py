# CS5720 Home Assignment 2 - Q4 Task 1: Edge detection with Sobel filters
# Shailesh Dhar Dwivedi (700767923)
#
# Here I load a grayscale image and convolve it with the Sobel X and Sobel Y
# kernels using OpenCV. Sobel X picks up vertical edges (where brightness changes
# from left to right) and Sobel Y picks up horizontal edges (where it changes
# from top to bottom). The original image and both results are shown side by side.
#
# Usage:
#   python q4_task1_sobel_edges.py              -> uses the built-in sample image
#   python q4_task1_sobel_edges.py photo.jpg    -> uses your own image instead

import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")  # save the figure to a file instead of opening a window
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("outputs", exist_ok=True)
os.makedirs("images", exist_ok=True)


def make_sample_image(path):
    # The assignment says any sample image is fine, so I draw a simple one with
    # OpenCV: a rectangle, a circle, a triangle and some text on a dark
    # background. Straight vertical and horizontal lines make it easy to see the
    # difference between Sobel X and Sobel Y.
    img = np.full((300, 400), 40, dtype=np.uint8)                   # dark gray background
    cv2.rectangle(img, (30, 40), (170, 200), 200, -1)               # filled light rectangle
    cv2.circle(img, (280, 110), 70, 255, -1)                        # filled white circle
    triangle = np.array([[220, 280], [380, 280], [300, 200]], np.int32)
    cv2.fillPoly(img, [triangle], 140)                              # filled mid-gray triangle
    cv2.putText(img, "CS5720", (30, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 230, 3)
    cv2.imwrite(path, img)


# ---- Load the grayscale image ----
# Use the image path from the command line if one was given, otherwise create
# (or reuse) the sample image.
if len(sys.argv) > 1:
    image_path = sys.argv[1]
else:
    image_path = os.path.join("images", "sample.png")
    if not os.path.exists(image_path):
        make_sample_image(image_path)

# IMREAD_GRAYSCALE loads the image as a single channel of brightness values 0-255
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if image is None:
    sys.exit(f"Could not read image: {image_path}")
print(f"Loaded {image_path} with shape {image.shape}")

# ---- The Sobel kernels from the assignment ----
# Sobel X: left column negative, right column positive, so it measures how much
#          brighter the right side is than the left. Strong at vertical edges.
# Sobel Y: top row negative, bottom row positive, so it measures how much brighter
#          the bottom is than the top. Strong at horizontal edges.
# The middle row/column has weight 2 so the centre pixel counts more, which
# smooths out some of the noise.
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float32)
sobel_y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]], dtype=np.float32)

# ---- Apply the filters ----
# cv2.filter2D slides the kernel over the image (the same operation as a conv
# layer). I use CV_64F as the output type because the results can be negative
# (bright-to-dark edges). With 8-bit unsigned output those would get clipped to 0.
edges_x = cv2.filter2D(image, cv2.CV_64F, sobel_x)
edges_y = cv2.filter2D(image, cv2.CV_64F, sobel_y)

# For display, I only care how strong the edge is, not which way it goes, so I
# take the absolute value and convert back to 0-255.
edges_x_display = cv2.convertScaleAbs(edges_x)
edges_y_display = cv2.convertScaleAbs(edges_y)

# ---- Display the three images side by side ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, img, title in zip(axes,
                          [image, edges_x_display, edges_y_display],
                          ["Original image", "Sobel X (vertical edges)", "Sobel Y (horizontal edges)"]):
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")  # hide the pixel axes, they're not useful here
fig.tight_layout()

out_path = os.path.join("outputs", "q4_sobel_edges.png")
fig.savefig(out_path, dpi=120)
print(f"Saved the three images to {out_path}")
