import cv2
import numpy as np

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    low = np.array([100, 120, 70])
    high = np.array([140, 255, 255])
    mask = cv2.inRange(hsv, low, high)
    cv2.imshow("camera", frame)
    cv2.imshow("mask", mask)
    if cv2.waitKey(1) & 0xFF== ord('q'):
        break
    cap.release(); cv2.destroyAllWindows()

contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
if contours:
    c = max(contours, key=cv2.contourArea)
    M = cv2.moments(c)
    if M["m00"] > 0:
        cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])

    