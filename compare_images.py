import cv2
import numpy as np

# Step 1: Load the images
img1 = cv2.imread("standard.jpg")
img2 = cv2.imread("damaged.jpg")

# Step 2: Resize both to same dimensions (so comparison works)
h, w = img1.shape[:2]
img2 = cv2.resize(img2, (w, h))

# Step 3: Convert to grayscale (easier for comparison)
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# Step 4: Compute absolute difference
diff = cv2.absdiff(gray1, gray2)

# Step 5: Threshold to highlight strong differences
_, diff_thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

# Step 6: Clean up noise (optional)
kernel = np.ones((5,5), np.uint8)
diff_clean = cv2.morphologyEx(diff_thresh, cv2.MORPH_CLOSE, kernel)

# Step 7: Create an overlay to visualize differences in red
overlay = img2.copy()
overlay[diff_clean == 255] = [0, 0, 255]  # mark differences in red

# Step 8: Save results
cv2.imwrite("difference_gray.jpg", diff)
cv2.imwrite("difference_mask.jpg", diff_clean)
cv2.imwrite("overlay_result.jpg", overlay)

print("✅ Comparison complete! Check 'overlay_result.jpg' to see the highlighted damaged areas.")
