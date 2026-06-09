import os
import cv2
import json

# =========================================
# CREATE FOLDERS
# =========================================

os.makedirs(
    "datasets/users",
    exist_ok=True
)

os.makedirs(
    "models",
    exist_ok=True
)

# =========================================
# USER INPUT
# =========================================

user_id = input(
    "Enter User ID: "
)

gender = input(
    "Enter Gender (Male/Female): "
)

# =========================================
# SAVE USER DETAILS
# =========================================

users_file = "models/users.json"

if os.path.exists(users_file):

    with open(users_file, "r") as f:
        users = json.load(f)

else:

    users = {}

users[user_id] = {
    "gender": gender
}

with open(users_file, "w") as f:

    json.dump(
        users,
        f,
        indent=4
    )

# =========================================
# CREATE USER FOLDER
# =========================================

path = f"datasets/users/{user_id}"

os.makedirs(path, exist_ok=True)

# =========================================
# START CAMERA
# =========================================

cam = cv2.VideoCapture(
    0,
    cv2.CAP_DSHOW
)

detector = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

count = 0

print("\nCapturing Faces...\n")

while True:

    ret, frame = cam.read()

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = detector.detectMultiScale(
        gray,
        1.3,
        5
    )

    for (x,y,w,h) in faces:

        count += 1

        face = frame[y:y+h, x:x+w]

        face = cv2.resize(
            face,
            (224,224)
        )

        cv2.imwrite(
            f"{path}/{count}.jpg",
            face
        )

        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            f"Images: {count}",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,255),
            2
        )

    cv2.imshow(
        "Register User",
        frame
    )

    if cv2.waitKey(1) == 27:
        break

    if count >= 50:
        break

cam.release()
cv2.destroyAllWindows()

print("\nUser Registered Successfully")