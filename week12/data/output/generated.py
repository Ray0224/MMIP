import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os

os.makedirs('output', exist_ok=True)
img_path = 'images/sample.jpg'
img = cv2.imread(img_path)
if img is None:
    # Try alternative path
    img_path = 'sample.jpg'
    img = cv2.imread(img_path)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
height, width = gray.shape
total_pixels = int(width * height)
mean_val = float(np.mean(gray))
std_val = float(np.std(gray))

bright_count = int(np.sum(gray >= 250))
dark_count = int(np.sum(gray <= 5))
bright_percent = float((bright_count / total_pixels) * 100)
dark_percent = float((dark_count / total_pixels) * 100)

hist, _ = np.histogram(gray.ravel(), bins=256, range=[0, 256])
histogram_total = int(np.sum(hist))
validated = bool(histogram_total == total_pixels)

plt.figure()
plt.title('Grayscale Histogram')
plt.xlabel('Bin')
plt.ylabel('Frequency')
plt.plot(hist, color='black')
plt.xlim([0, 256])
plt.savefig('output/quiz3_histogram.png')
plt.close()

results = {
    'width': width,
    'height': height,
    'total_pixels': total_pixels,
    'mean': mean_val,
    'std': std_val,
    'bright_count': bright_count,
    'dark_count': dark_count,
    'bright_percent': bright_percent,
    'dark_percent': dark_percent,
    'histogram_total': histogram_total,
    'validated': validated
}

with open('output/quiz3_quality_results.json', 'w') as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))