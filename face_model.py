import warnings

import cv2
import numpy as np

warnings.filterwarnings("ignore")

try:
    import torch
    from PIL import Image
    from torchvision import transforms

    TORCH_AVAILABLE = True
except Exception:
    torch = None
    Image = None
    transforms = None
    TORCH_AVAILABLE = False

try:
    from facenet_pytorch import InceptionResnetV1, MTCNN

    FACENET_AVAILABLE = True
except Exception:
    FACENET_AVAILABLE = False

try:
    from insightface.app import FaceAnalysis

    INSIGHTFACE_AVAILABLE = True
except Exception:
    INSIGHTFACE_AVAILABLE = False

try:
    from deepface import DeepFace

    DEEPFACE_AVAILABLE = True
except Exception:
    DEEPFACE_AVAILABLE = False


class FaceRecognitionModel:
    """Multi-backend face embedding model with automatic fallback."""

    def __init__(self, model_type="FaceNet", device="cpu", confidence_threshold=0.90):
        self.model_type = model_type
        self.confidence_threshold = confidence_threshold

        if device == "auto":
            self.device = (
                "cuda"
                if TORCH_AVAILABLE and torch.cuda.is_available()
                else "cpu"
            )
        else:
            self.device = device

        self.embedding_size = 128
        self.preprocess = None

        normalized = (model_type or "FaceNet").strip().lower()
        if normalized == "arcface":
            self.setup_arcface()
        elif normalized == "deepface":
            self.setup_deepface()
        else:
            self.setup_facenet()

        if self.model_type == "FaceNet":
            self.setup_preprocessing()

    def setup_preprocessing(self):
        if not TORCH_AVAILABLE or transforms is None:
            return

        self.preprocess = transforms.Compose(
            [
                transforms.Resize((160, 160)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )

    def setup_facenet(self):
        if not (TORCH_AVAILABLE and FACENET_AVAILABLE):
            self.setup_arcface()
            return

        try:
            self.detector = MTCNN(
                keep_all=True,
                device=self.device,
                min_face_size=40,
                thresholds=[0.6, 0.7, 0.7],
                post_process=True,
            )
            self.recognizer = InceptionResnetV1(
                pretrained="vggface2",
                classify=False,
                device=self.device,
            ).eval()
            self.embedding_size = 512
            self.model_type = "FaceNet"
        except Exception:
            self.setup_arcface()

    def setup_arcface(self):
        if not INSIGHTFACE_AVAILABLE:
            self.setup_opencv()
            return

        try:
            self.app = FaceAnalysis(
                name="buffalo_l",
                providers=["CPUExecutionProvider"],
            )
            self.app.prepare(ctx_id=-1, det_size=(640, 640))
            self.embedding_size = 512
            self.model_type = "ArcFace"
        except Exception:
            self.setup_opencv()

    def setup_deepface(self):
        if not DEEPFACE_AVAILABLE:
            self.setup_arcface()
            return

        try:
            self.deepface = DeepFace
            self.embedding_size = 2622
            self.model_type = "DeepFace"
        except Exception:
            self.setup_arcface()

    def setup_opencv(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.embedding_size = 128
        self.model_type = "OpenCV"

    def detect_faces(self, image):
        if self.model_type == "ArcFace":
            faces = self.app.get(image)
            return faces if faces else []

        if self.model_type == "FaceNet" and hasattr(self, "detector"):
            boxes, probs = self.detector.detect(image)
            if boxes is not None:
                return boxes, probs
            return None, None

        if self.model_type == "OpenCV":
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            return self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(50, 50),
                maxSize=(500, 500),
            )

        return []

    def extract_face(self, image, face_info):
        if self.model_type != "FaceNet" or self.preprocess is None:
            return None

        x1, y1, x2, y2 = [int(coord) for coord in face_info]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)

        face_img = image[y1:y2, x1:x2]
        if face_img.size == 0:
            return None

        face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        face_tensor = self.preprocess(face_pil).unsqueeze(0)
        if TORCH_AVAILABLE:
            face_tensor = face_tensor.to(self.device)

        with torch.no_grad():
            embedding = self.recognizer(face_tensor)

        return embedding.cpu().numpy().flatten()

    def generate_embedding(self, image):
        try:
            if image is None or not hasattr(image, "shape"):
                return None

            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

            if self.model_type == "ArcFace":
                faces = self.app.get(image)
                if faces:
                    largest_face = max(
                        faces,
                        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                    )
                    return largest_face.embedding.astype(np.float32)
                return None

            if self.model_type == "FaceNet":
                boxes, probs = self.detector.detect(image)
                if boxes is not None and len(boxes) > 0:
                    probs = np.array(probs)
                    best_idx = int(np.argmax(probs))
                    best_prob = probs[best_idx] if probs.size else 0.0
                    if best_prob >= self.confidence_threshold:
                        return self.extract_face(image, boxes[best_idx])
                    # Best-effort fallback when confidence is low.
                    return self.extract_face(image, boxes[best_idx])
                return None

            if self.model_type == "DeepFace":
                embeddings = self.deepface.represent(
                    image,
                    model_name="Facenet",
                    enforce_detection=False,
                    detector_backend="opencv",
                )
                if embeddings:
                    return np.array(embeddings[0]["embedding"], dtype=np.float32)
                return None

            if self.model_type == "OpenCV":
                faces = self.detect_faces(image)
                if len(faces) == 0:
                    return None

                largest = max(faces, key=lambda f: f[2] * f[3])
                x, y, w, h = largest
                face_img = image[y : y + h, x : x + w]
                if face_img.size == 0:
                    return None

                face_resized = cv2.resize(face_img, (128, 128))
                hist = cv2.calcHist(
                    [face_resized],
                    [0, 1, 2],
                    None,
                    [8, 8, 8],
                    [0, 256, 0, 256, 0, 256],
                )
                return cv2.normalize(hist, None).flatten().astype(np.float32)

            return None
        except Exception:
            return None

    def calculate_similarity(self, embedding1, embedding2):
        if embedding1 is None or embedding2 is None:
            return 0.0

        emb1 = np.asarray(embedding1, dtype=np.float32).flatten()
        emb2 = np.asarray(embedding2, dtype=np.float32).flatten()
        min_len = min(len(emb1), len(emb2))
        if min_len == 0:
            return 0.0

        emb1 = emb1[:min_len]
        emb2 = emb2[:min_len]

        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        if norm1 == 0 or norm2 == 0:
            return 0.0

        similarity = float(np.dot(emb1, emb2) / (norm1 * norm2))
        return (similarity + 1.0) / 2.0

    def get_model_info(self):
        return {
            "model_type": self.model_type,
            "embedding_size": self.embedding_size,
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
        }
