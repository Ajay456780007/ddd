# DUMMY GRAD_CAM

import cv2
import numpy as np


def grad_cam_no_model_rice_leaf(img_bgr):
    """
    Highlight diseased regions in a rice leaf image based on color heuristics (no model used).

    Args:
        img_bgr: Input image in BGR format (as loaded by OpenCV).

    Returns:
        heatmap: Grayscale mask representing importance of diseased area (normalized).
        superimposed_img: Original image with heatmap overlay highlighting disease.
    """

    # Convert BGR to HSV for better color segmentation
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Define color ranges for healthy green (rice leaf) and diseased areas (yellow to gray)
    # Healthy green range (approximate)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])

    # Diseased areas: yellow and gray shades (approximate HSV ranges)
    lower_yellow = np.array([15, 40, 40])
    upper_yellow = np.array([35, 255, 255])

    # Gray can be low saturation and mid to high value in HSV
    lower_gray = np.array([0, 0, 50])
    upper_gray = np.array([180, 50, 200])

    # Create masks for healthy, yellow and gray areas
    mask_green = cv2.inRange(img_hsv, lower_green, upper_green)
    mask_yellow = cv2.inRange(img_hsv, lower_yellow, upper_yellow)
    mask_gray = cv2.inRange(img_hsv, lower_gray, upper_gray)

    # Combine yellow and gray masks as potential disease areas
    disease_mask = cv2.bitwise_or(mask_yellow, mask_gray)

    # Optional: Remove small noise via morphological operations
    kernel = np.ones((5, 5), np.uint8)
    disease_mask_clean = cv2.morphologyEx(disease_mask, cv2.MORPH_OPEN, kernel)
    disease_mask_clean = cv2.morphologyEx(disease_mask_clean, cv2.MORPH_DILATE, kernel)

    # Normalize mask to range 0-1 as heatmap
    heatmap = disease_mask_clean.astype(float) / 255.0

    # Convert heatmap to color heatmap using colormap
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # Superimpose heatmap on original image (weighted)
    superimposed_img = cv2.addWeighted(img_bgr, 0.7, heatmap_color, 0.4, 0)

    return heatmap, superimposed_img


import matplotlib.pyplot as plt


def plot_grad_cam_output(heatmap, superimposed_img, title_prefix="Grad-CAM"):
    """
    Plots the heatmap and the superimposed image side by side.

    Args:
        heatmap: The heatmap array (2D or 3D).
        superimposed_img: The original image with heatmap overlay (BGR or RGB).
        title_prefix: Prefix for plot titles.
    """
    plt.figure(figsize=(10, 4))

    # Plot heatmap
    plt.subplot(1, 2, 1)
    if heatmap.ndim == 2:  # Grayscale heatmap
        plt.imshow(heatmap, cmap='jet')
    else:  # Color heatmap in BGR or RGB
        plt.imshow(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB))
    plt.title(f"{title_prefix} Heatmap")
    plt.axis('off')

    # Plot superimposed image
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
    plt.title(f"{title_prefix} Superimposed")
    plt.axis('off')

    plt.tight_layout()
    plt.show()


img = cv2.imread("../Dataset/DB1/archive/Bacterialblight/BACTERAILBLIGHT3_018.jpg")
a, b = grad_cam_no_model_rice_leaf(img)
plot_grad_cam_output(a, b)
