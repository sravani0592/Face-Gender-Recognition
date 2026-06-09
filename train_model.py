import os
import cv2
import pickle
import numpy as np

from insightface.app import FaceAnalysis

# =========================================
# LOAD INSIGHTFACE
# =========================================

app = FaceAnalysis()

app.prepare(
    ctx_id=0,
    det_size=(320,320)
)

# =========================================
# DATASET PATH
# =========================================

dataset_path = "datasets/users"

database = {}

print("\nTraining Started...\n")

# =========================================
# READ USERS
# =========================================

for user in os.listdir(dataset_path):

    user_path = os.path.join(
        dataset_path,
        user
    )

    embeddings = []

    for image_name in os.listdir(user_path):

        image_path = os.path.join(
            user_path,
            image_name
        )

        image = cv2.imread(image_path)

        faces = app.get(image)

        if len(faces) > 0:

            emb = faces[0].embedding

            embeddings.append(emb)

    if len(embeddings) > 0:

        mean_embedding = np.mean(
            embeddings,
            axis=0
        )

        database[user] = mean_embedding

        print(f"{user} Trained")

# =========================================
# SAVE DATABASE
# =========================================

with open(
    "models/face_db.pkl",
    "wb"
) as f:

    pickle.dump(
        database,
        f
    )

print("\nTraining Completed")