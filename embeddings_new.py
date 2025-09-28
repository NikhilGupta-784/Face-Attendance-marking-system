import insightface
from insightface.app import FaceAnalysis
import cv2
import numpy as np
import glob
import os
import json
from tqdm import tqdm

def l2_normalize(embedding):
    return embedding / np.linalg.norm(embedding)

# Initialize InsightFace
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

data_folder = "data/new_2"
embeddings_dict = {}

folders = sorted(glob.glob(os.path.join(data_folder, "*")))
total_imgs = sum(len(glob.glob(os.path.join(f, "*.jpg"))) for f in folders)

with tqdm(total=total_imgs, desc="Building embeddings", unit="img") as pbar:
    for folder_path in folders:
        roll = os.path.basename(folder_path)
        img_paths = sorted(glob.glob(os.path.join(folder_path, "*.jpg")))
        for img_path in img_paths:
            img = cv2.imread(img_path)
            if img is None:
                pbar.update(1)
                continue
            faces = app.get(img)
            if faces:
                ref_emb = l2_normalize(faces[0].embedding).tolist()  # convert to list for JSON
                embeddings_dict.setdefault(roll, []).append(ref_emb)
            pbar.update(1)

# Save embeddings
with open("face_embeddings.txt", "w") as f:
    json.dump(embeddings_dict, f)

print("✅ Embeddings saved to face_embeddings.txt")
