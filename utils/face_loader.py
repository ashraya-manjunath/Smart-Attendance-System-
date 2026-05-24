import os
import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1
from torchvision import transforms
from PIL import Image

# Initialize the FaceNet model
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_resnet_model = None

def get_resnet_model():
    """Lazily load and return the InceptionResnetV1 model."""
    global _resnet_model
    if _resnet_model is None:
        try:
            _resnet_model = InceptionResnetV1(pretrained="vggface2").eval().to(_device)
        except Exception:
            # Fallback to CPU if GPU load fails
            _resnet_model = InceptionResnetV1(pretrained="vggface2").eval().to(torch.device("cpu"))
    return _resnet_model

# Standard preprocessing for FaceNet
face_transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

def get_face_vector(image_file):
    """Convert an image file path to a face embedding vector"""
    frame = cv2.imread(image_file)
    if frame is None:
        return None

    # Convert to RGB and then to PIL
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)

    # Transform to tensor
    tensor = face_transform(pil_img).unsqueeze(0).to(_device)

    # Get the embedding
    model = get_resnet_model()
    with torch.no_grad():
        vector = model(tensor)

    return vector.cpu().numpy()[0]

def load_faces(folder_path="data/known_faces"):
    """
    Scans the folder for registered face images.
    Supports both subfolders (one per person) or direct files.
    """
    vectors = []
    names = []

    if not os.path.exists(folder_path):
        print(f"Error: Folder {folder_path} not found")
        return np.array([]), []

    # Iterate through the main directory
    for item in os.listdir(folder_path):
        item_full_path = os.path.join(folder_path, item)

        # Case 1: Folder per person (Recommended)
        if os.path.isdir(item_full_path):
            person_name = item
            for img_file in os.listdir(item_full_path):
                if os.path.splitext(img_file)[1].lower() in IMAGE_EXT:
                    img_full_path = os.path.join(item_full_path, img_file)
                    v = get_face_vector(img_full_path)
                    if v is not None:
                        vectors.append(v)
                        names.append(person_name)

        # Case 2: Individual image files directly in the root
        else:
            if os.path.splitext(item)[1].lower() in IMAGE_EXT:
                v = get_face_vector(item_full_path)
                if v is not None:
                    vectors.append(v)
                    names.append(item) # Label is the filename

    if not vectors:
        print("No images found in database.")
        return np.array([]), []

    # Compute a mean embedding per-person to reduce noise from multiple images
    persons = {}
    for v, n in zip(vectors, names):
        persons.setdefault(n, []).append(v)

    mean_vecs = []
    labels = []
    for name, vecs in persons.items():
        stacked = np.vstack(vecs)
        mean = np.mean(stacked, axis=0)
        # L2 normalize
        norm = np.linalg.norm(mean)
        if norm > 0:
            mean = mean / norm
        mean_vecs.append(mean)
        labels.append(name)

    print(f"Loaded {len(labels)} persons with mean embeddings (from {len(names)} images).")
    return np.array(mean_vecs), labels


def load_faces_detailed(folder_path="data/known_faces"):
    """Load per-image normalized embeddings and their labels.

    Returns (embeddings_array, labels_list)
    embeddings_array: shape (N, D) with L2-normalized vectors
    labels_list: list of length N with person names
    """
    vectors = []
    names = []

    if not os.path.exists(folder_path):
        print(f"Error: Folder {folder_path} not found")
        return np.array([]), []

    for item in os.listdir(folder_path):
        item_full_path = os.path.join(folder_path, item)
        if os.path.isdir(item_full_path):
            person_name = item
            for img_file in os.listdir(item_full_path):
                if os.path.splitext(img_file)[1].lower() in IMAGE_EXT:
                    img_full_path = os.path.join(item_full_path, img_file)
                    v = get_face_vector(img_full_path)
                    if v is not None:
                        # normalize per-image
                        norm = np.linalg.norm(v)
                        if norm > 0:
                            v = v / norm
                        vectors.append(v)
                        names.append(person_name)
        else:
            if os.path.splitext(item)[1].lower() in IMAGE_EXT:
                v = get_face_vector(item_full_path)
                if v is not None:
                    norm = np.linalg.norm(v)
                    if norm > 0:
                        v = v / norm
                    vectors.append(v)
                    names.append(item)

    if not vectors:
        print("No images found in database.")
        return np.array([]), []

    return np.array(vectors), names


def compute_embeddings(folder_path="data/known_faces", progress_callback=None):
    """Compute per-person mean L2-normalized embeddings with optional progress callback.

    progress_callback(completed, total) will be called if provided.
    Returns (mean_vecs_array, labels_list)
    """
    # gather all image paths first
    items = []
    if not os.path.exists(folder_path):
        return np.array([]), []

    for person in os.listdir(folder_path):
        pfull = os.path.join(folder_path, person)
        if os.path.isdir(pfull):
            for img in os.listdir(pfull):
                if os.path.splitext(img)[1].lower() in IMAGE_EXT:
                    items.append((person, os.path.join(pfull, img)))
        else:
            if os.path.splitext(person)[1].lower() in IMAGE_EXT:
                items.append((os.path.splitext(person)[0], os.path.join(folder_path, person)))

    total = len(items)
    if total == 0:
        return np.array([]), []

    persons = {}
    for idx, (name, path) in enumerate(items, start=1):
        v = get_face_vector(path)
        if v is None:
            continue
        # normalize per-image
        norm = np.linalg.norm(v)
        if norm > 0:
            v = v / norm
        persons.setdefault(name, []).append(v)
        if progress_callback:
            try:
                progress_callback(idx, total)
            except Exception:
                pass

    labels = []
    mean_vecs = []
    for name, vecs in persons.items():
        stacked = np.vstack(vecs)
        mean = np.mean(stacked, axis=0)
        nrm = np.linalg.norm(mean)
        if nrm > 0:
            mean = mean / nrm
        mean_vecs.append(mean)
        labels.append(name)

    return np.array(mean_vecs), labels