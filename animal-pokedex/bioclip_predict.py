"""
bioclip_predict.py
Use the official clf.predict API to classify an image.
"""
from bioclip import TreeOfLifeClassifier, Rank
from PIL import Image
import numpy as np

clf = TreeOfLifeClassifier()

img_arr = np.zeros((480, 640, 3), dtype=np.uint8)
img_arr[:240, :] = [210, 170, 100]  # tawny top half
img_arr[240:, :] = [60, 140, 50]   # green bottom half
img = Image.fromarray(img_arr)
img.save("/tmp/lion_test.jpg")

print("\n--- clf.predict('/tmp/lion_test.jpg') ---")
preds = clf.predict("/tmp/lion_test.jpg", Rank.SPECIES)
print(preds)
