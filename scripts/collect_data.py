import cv2
import os

label = input("Enter Label Name: ")

save_path = f"dataset/{label}"

os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0

while True:

    ret, frame = cap.read()

    cv2.imshow("Capture Images", frame)

    key = cv2.waitKey(1)

    if key == ord("s"):

        img_name = f"{save_path}/{count}.jpg"

        cv2.imwrite(img_name, frame)

        count += 1

        print("Saved:", img_name)

    elif key == ord("q"):

        break

cap.release()

cv2.destroyAllWindows()