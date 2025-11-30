import cv2
import numpy as np
import os

proto_path = 'deploy.prototxt'
model_path = 'res10_300x300_ssd_iter_140000.caffemodel'
image_path = 'meeting.jpg'
confidence_threshold = 0.5

if not os.path.exists(proto_path) or not os.path.exists(model_path):
    print(f"错误：找不到 DNN 模型文件。请确保 {proto_path} 和 {model_path} 已放入项目文件夹。")
    exit()

net = cv2.dnn.readNetFromCaffe(proto_path, model_path)

img = cv2.imread(image_path)
if img is None:
    print(f"错误：无法读取图像文件：{image_path}")
    print("请确保图片存在且路径正确。")
    exit()

SCALE_FACTOR = 1.0
img_resized = cv2.resize(img,None,fx=SCALE_FACTOR,fy=SCALE_FACTOR,interpolation=cv2.INTER_LINEAR)

(h, w) = img_resized.shape[:2]

blob = cv2.dnn.blobFromImage(
    cv2.resize(img_resized, (300, 300)), 1.01,
    (300, 300), (104.0, 177.0, 123.0),
    False, False
)

net.setInput(blob)
detections = net.forward()

detected_faces = 0

for i in range(0, detections.shape[2]):
    confidence = detections[0, 0, i, 2]
    if confidence > confidence_threshold:
        detected_faces += 1
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h], dtype=np.float32)
        (startX, startY, endX, endY) = box.astype("int")

        startX = int(startX / SCALE_FACTOR)
        startY = int(startY / SCALE_FACTOR)
        endX = int(endX / SCALE_FACTOR)
        endY = int(endY / SCALE_FACTOR)

        (startX, startY) = (max(0, startX), max(0, startY))
        (endX, endY) = (min(endX, img.shape[1]), min(endY, img.shape[0]))

        cv2.rectangle(img, (startX, startY), (endX, endY), (0, 255, 0), 2)

        text = "{:.2f}%".format(confidence * 100)
        y = startY - 10 if startY - 10 > 10 else startY + 10
        cv2.putText(img,text,(startX, y),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

print(f"监测到", detected_faces, "张人脸")
cv2.imshow("Face", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

