import cv2

url = "http://192.168.31.125:8080/video"

cap = cv2.VideoCapture(url)

print("Opened:", cap.isOpened())

while True:
    ret, frame = cap.read()

    if not ret:
        print("No frame received")
        break

    cv2.imshow("Android Camera", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()