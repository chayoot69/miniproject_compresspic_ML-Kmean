import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from  sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from cv2 import kmeans, TERM_CRITERIA_MAX_ITER, TERM_CRITERIA_EPS, KMEANS_RANDOM_CENTERS
import cv2
from sklearn.datasets import make_blobs
#แปลง Mx3 แล้วก็แปลงให้เป็น float32 เพื่อไม่ให้ overflow
#นำเข้ารูป แปลง เป็น RGB
pic = cv2.imread('genji.jpg')
pic_rgb = cv2.cvtColor(pic, cv2.COLOR_BGR2RGB)

pic_data = pic_rgb.reshape((-1, 3))
pic_data = np.float32(pic_data)

print(len(np.unique(pic_data, axis=0)), 'unique RGB values out of', pic_data.shape[0], 'pixels')
cri = (TERM_CRITERIA_MAX_ITER | TERM_CRITERIA_EPS, 10, 1.0)
compactness, labels, centers = kmeans(data=pic_data, K=16, bestLabels=None, criteria=cri, attempts=10, flags=KMEANS_RANDOM_CENTERS)

#NumPy จะวิ่งไปดูพิกเซลตัวที่ 1 ใน labels เห็นเป็นเลข 0 มันจะไปควักเอาค่าสีจาก centers[0] (สีแดง) มาวาง
colors = centers[labels].reshape(-1,3)
result = colors.reshape(pic_rgb.shape)
result = result.astype(np.uint8)
plt.imshow(result)
plt.show()