import insightface
from insightface.app import FaceAnalysis
import cv2
import numpy as np
import json
from tqdm import tqdm

def l2_normalize(embedding):
    return embedding / np.linalg.norm(embedding)

Attendance = []

# Load precomputed embeddings
with open("face_embeddings.txt", "r") as f:
    reference_faces = json.load(f)

# Convert lists back to numpy arrays
reference_faces = {k: [np.array(e) for e in v] for k, v in reference_faces.items()}

# Initialize model only for detection
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

group_photo_path = "Resources/Group/g4.png"
group_img = cv2.imread(group_photo_path)
if group_img is None:
    raise FileNotFoundError(f"Could not read group photo at: {group_photo_path}")

group_faces = app.get(group_img)
if not group_faces:
    print("No faces detected in the group photo!!")
    raise SystemExit(0)

# Match faces
for face in tqdm(group_faces, desc="Matching group faces", unit="face"):
    box = face.bbox.astype(int)
    x1, y1, x2, y2 = box

    best_match = "Unknown"
    best_score = 1.2

    face_embedding = l2_normalize(face.embedding)

    for roll, ref_list in reference_faces.items():
        for ref_embedding in ref_list:
            dist = np.linalg.norm(face_embedding - ref_embedding)
            if dist < best_score:
                best_score = dist
                best_match = roll

    print(f"Best match: {best_match} (Score: {best_score:.2f})")

    if best_match != "Unknown":
        Attendance.append(best_match)

    color = (0, 255, 0) if best_match != "Unknown" else (0, 0, 255)
    cv2.rectangle(group_img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(group_img, best_match, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

out_path = "matched_faces.png"
cv2.imwrite(out_path, group_img)
print(f"✅ Processed image saved as '{out_path}'")
print("Attendance:", Attendance)
