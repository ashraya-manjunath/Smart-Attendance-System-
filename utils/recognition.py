import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from torchvision import transforms
from PIL import Image

# Load the Haar Cascade for face detection
# This is a pre-trained model provided by OpenCV
# Prefer MTCNN for detection if available (more accurate than Haar cascade)
_mtcnn = None
_haar = None

def get_mtcnn():
    """Lazily initialize and return an MTCNN detector if available, otherwise None."""
    global _mtcnn, _haar
    if _mtcnn is not None or _haar is not None:
        return _mtcnn, _haar
    try:
        _mtcnn = MTCNN(keep_all=True)
        _haar = None
    except Exception:
        _mtcnn = None
        _haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _mtcnn, _haar

# Setup FaceNet model using facenet-pytorch
# We use InceptionResnetV1 which is very accurate for face recognition
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_resnet_model = None

def get_resnet_model():
    global _resnet_model
    if _resnet_model is None:
        try:
            _resnet_model = InceptionResnetV1(pretrained="vggface2").eval().to(_device)
        except Exception:
            _resnet_model = InceptionResnetV1(pretrained="vggface2").eval().to(torch.device("cpu"))
    return _resnet_model

# Image transformation: Resize to 160x160 and convert to tensor
# The model expects normalized input in range [-1, 1]
face_transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

def detect_faces(img):
    """Detect all faces in the given BGR frame"""
    coords = []
    # Use MTCNN if available
    mtcnn, face_detector = get_mtcnn()
    if mtcnn is not None:
        try:
            # mtcnn expects RGB
            from PIL import Image
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            boxes, _ = mtcnn.detect(pil)
            if boxes is None:
                return []
            for b in boxes:
                x1, y1, x2, y2 = [int(max(0, v)) for v in b]
                coords.append((x1, y1, x2, y2))
            return coords
        except Exception:
            pass

    # Fallback to Haar cascade
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    boxes = face_detector.detectMultiScale(
        gray_img,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )
    for (x, y, w, h) in boxes:
        coords.append((int(x), int(y), int(x + w), int(y + h)))
    return coords

def extract_embedding(face_image):
    """Generate the unique 512-dimension vector for a face"""
    if isinstance(face_image, np.ndarray):
        face_image = Image.fromarray(face_image)

    # Transform and add batch dimension
    img_tensor = face_transform(face_image).unsqueeze(0).to(_device)

    # Pass through the neural network
    model = get_resnet_model()
    with torch.no_grad():
        features = model(img_tensor)

    vec = features.cpu().numpy()[0]
    # L2-normalize embedding for cosine similarity
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec

def recognize(face_crop, db_embeddings, db_labels, distance_threshold=None):
    """Compare detected face against the database of known students"""
    if face_crop is None or face_crop.size == 0:
        return "Unknown"

    if len(db_embeddings) == 0:
        return "Unknown"

    # Get the embedding for the current face (normalized)
    current_emb = extract_embedding(face_crop)

    # Ensure db_embeddings are numpy array and normalized
    db_emb = np.array(db_embeddings)
    if db_emb.ndim == 1:
        db_emb = db_emb.reshape(1, -1)

    # Normalize db embeddings just in case
    norms = np.linalg.norm(db_emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    db_emb = db_emb / norms

    # Cosine similarity (dot product since vectors are normalized)
    sims = db_emb.dot(current_emb)
    best_index = int(np.argmax(sims))
    best_score = float(sims[best_index])

    # Determine threshold: use provided or environment config
    try:
        if distance_threshold is None:
            import os
            from config import RECOGNITION_THRESHOLD
            distance_threshold = float(os.getenv('RECOGNITION_THRESHOLD', RECOGNITION_THRESHOLD))
    except Exception:
        distance_threshold = 0.6

    # Higher score = more similar (1.0 is perfect match)
    if best_score >= distance_threshold:
        return db_labels[best_index]

    return "Unknown"