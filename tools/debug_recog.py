import os
import cv2
from utils.recognition import detect_faces, recognize, extract_embedding
from utils.face_loader import load_faces

ROOT = os.path.join('data','known_faces')
IMAGE_EXT = {'.jpg','.jpeg','.png','.bmp'}

# find an image file that is not in quarantine
img_path = None
for person in os.listdir(ROOT):
    pfull = os.path.join(ROOT, person)
    if os.path.isdir(pfull):
        for f in os.listdir(pfull):
            if os.path.splitext(f)[1].lower() in IMAGE_EXT:
                img_path = os.path.join(pfull, f)
                break
    if img_path:
        break

print('test image:', img_path)
if not img_path:
    raise SystemExit('No image found to test')

img = cv2.imread(img_path)
print('img shape:', None if img is None else img.shape)

# detect faces
boxes = detect_faces(img)
print('detected boxes:', boxes)

# load known embeddings
db_emb, db_labels = load_faces(ROOT)
print('loaded db persons:', db_labels)
print('db_emb shape:', None if db_emb is None else db_emb.shape)

if boxes:
    for b in boxes:
        x1,y1,x2,y2 = b
        # convert to RGB crop as dashboard does
        crop_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[y1:y2, x1:x2]
        print('crop shape:', crop_rgb.shape)
        # run recognition
        name = recognize(crop_rgb, db_emb, db_labels)
        emb = extract_embedding(crop_rgb)
        print('recognized:', name)
        if db_emb is not None and len(db_emb)>0:
            import numpy as np
            sims = np.array(db_emb).dot(emb)
            print('sims:', sims)
else:
    print('No faces detected')
