# 🎭 Face Recognition Attendance System  

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)  
![Dependencies](https://img.shields.io/badge/dependencies-insightface%2C%20opencv%2C%20numpy%2C%20tqdm-brightgreen)   

This project uses **[InsightFace](https://github.com/deepinsight/insightface)** for face detection and recognition to automate attendance marking from group photos. The workflow is simple: first build and store reference embeddings for known faces, then match faces in group photos against those stored embeddings to mark attendance.  


## Project Structure

.
├── build_embeddings.py     # Extracts embeddings from reference images & saves to file
├── match_group_faces.py    # Matches group photo faces against stored embeddings
├── requirements.txt        # Required Python packages
├── face_embeddings.txt     # Auto-generated embeddings file (after step 1)
├── Resources/
│   └── Group/              # Store group photos here (e.g., g4.png)
└── data/
    └── new_2/              # Reference images (organized per person)
        ├── Alice/
        │   ├── img1.jpg
        │   └── img2.jpg
        ├── Bob/
        │   ├── photo1.jpg
        │   └── photo2.jpg
        └── ...



## Installation
1. Clone this repository or copy the files into a project folder.

2. Create a virtual environment (recommended):
`python -m venv venv`

`venv\Scripts\activate` # Windows

3. Install the dependencies
`pip install -r requirements.txt`


## Usage Guide

**Step 1 – Build Embeddings**

Run the script to process all reference images inside data/new_2/ and store embeddings in `face_embeddings.txt.`

`python build_embeddings.py`

data/new_2/
    Alice/
        img1.jpg
        img2.jpg
    Bob/
        photo1.jpg
        photo2.jpg


**Step 2 – Match Faces in Group Photo**

-> Run the matching script: `python match_group_faces.py`

-> The script will ask you to enter the group photo filename (e.g., g4.png).

-> If no extension is provided, it tries .png, .jpg, .jpeg.

->Images are searched inside Resources/Group/ by default.

✔️ Output:

Labeled image with bounding boxes → Resources/Group/{filename}_matched.png

Attendance list printed in terminal


> ✅ Example Workflow

```python
# Step 1: Build embeddings
python build_embeddings.py

# Step 2: Match faces in a group photo
python match_group_faces.py

# Enter: g4.png (when prompted)

```

> Console Output Example:

```python
Best match: 1 (Score: 0.62)
Best match: 2 (Score: 0.71)

Attendance: ['1', '2']
✅ Processed image saved as 'Resources/Group/g4_matched.png'
```

## Output Image

After running the matching script, the output image will be saved in `Matched Images` with bounding boxes and labels for each recognized face. For example:

![Matched Group Photo](Matched images\g7matched.png)

This image visually indicates which individuals were detected and marked present in the attendance list.




