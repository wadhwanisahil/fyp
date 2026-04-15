import os
import math
import warnings
from dataclasses import dataclass, field
from typing import List, Optional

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
    InceptionResnetV1 = None
    MTCNN = None
    FACENET_AVAILABLE = False


@dataclass
class DetectedFace:
    bbox: np.ndarray
    probability: float
    landmarks: np.ndarray
    alignment_angle: float = 0.0

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))


@dataclass
class FaceEmbeddingResult:
    status: str
    message: str
    embedding: Optional[np.ndarray] = None
    faces: List[DetectedFace] = field(default_factory=list)
    aligned_face: Optional[np.ndarray] = None


class FaceRecognitionModel:
    """FaceNet-based facial recognition pipeline with MTCNN detection."""

    def __init__(self, model_type="FaceNet", device="cpu", confidence_threshold=0.80):
        normalized = (model_type or "FaceNet").strip().lower()
        if normalized != "facenet":
            raise ValueError(
                "RegFace now supports only the deep-learning FaceNet pipeline. "
                "Set FACE_MODEL_TYPE=FaceNet and install the required dependencies."
            )

        if not (TORCH_AVAILABLE and FACENET_AVAILABLE and Image is not None and transforms is not None):
            raise RuntimeError(
                "FaceNet dependencies are not installed. "
                "Install torch, torchvision, pillow, and facenet-pytorch."
            )

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_type = "FaceNet"
        self.detector_name = "MTCNN"
        self.alignment_name = "Eye-Based Alignment"
        self.embedding_size = 512
        self.confidence_threshold = float(confidence_threshold)

        cache_root = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            ".model_cache",
            "torch",
        )
        os.makedirs(cache_root, exist_ok=True)
        os.environ["TORCH_HOME"] = cache_root
        torch.hub.set_dir(cache_root)

        self.detector = MTCNN(
            keep_all=True,
            device=self.device,
            min_face_size=40,
            thresholds=[0.6, 0.7, 0.8],
            post_process=False,
            select_largest=False,
        )
        self.recognizer = InceptionResnetV1(
            pretrained="vggface2",
            classify=False,
            device=self.device,
        ).eval()

        self.preprocess = transforms.Compose(
            [
                transforms.Resize((160, 160)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )

    def prepare_image(self, image):
        if image is None or not hasattr(image, "shape"):
            return None

        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        return image

    def detect_faces(self, image):
        prepared = self.prepare_image(image)
        if prepared is None:
            return []

        rgb_image = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)
        boxes, probs, landmarks = self.detector.detect(rgb_image, landmarks=True)
        if boxes is None or probs is None or landmarks is None:
            return []

        detections = []
        for box, prob, keypoints in zip(boxes, probs, landmarks):
            if box is None or keypoints is None:
                continue
            score = float(prob) if prob is not None else 0.0
            if score < self.confidence_threshold:
                continue

            detections.append(
                DetectedFace(
                    bbox=np.asarray(box, dtype=np.float32),
                    probability=score,
                    landmarks=np.asarray(keypoints, dtype=np.float32),
                )
            )

        return sorted(detections, key=lambda face: face.area, reverse=True)

    def crop_square(self, image, center, size):
        if image is None or size <= 0:
            return None

        size = max(1, int(round(size)))
        cx, cy = float(center[0]), float(center[1])
        half = size / 2.0

        x1 = int(round(cx - half))
        y1 = int(round(cy - half))
        x2 = x1 + size
        y2 = y1 + size

        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - image.shape[1])
        pad_bottom = max(0, y2 - image.shape[0])

        if any((pad_left, pad_top, pad_right, pad_bottom)):
            image = cv2.copyMakeBorder(
                image,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                borderType=cv2.BORDER_REFLECT,
            )
            x1 += pad_left
            x2 += pad_left
            y1 += pad_top
            y2 += pad_top

        face_crop = image[y1:y2, x1:x2]
        return face_crop if face_crop.size else None

    def align_face(self, image, face_info, padding_ratio=0.30):
        prepared = self.prepare_image(image)
        if prepared is None:
            return None, 0.0

        landmarks = np.asarray(face_info.landmarks, dtype=np.float32)
        if landmarks.shape[0] < 2:
            return None, 0.0

        left_eye = landmarks[0]
        right_eye = landmarks[1]
        eye_center = tuple(((left_eye + right_eye) / 2.0).tolist())

        dy = float(right_eye[1] - left_eye[1])
        dx = float(right_eye[0] - left_eye[0])
        angle = math.degrees(math.atan2(dy, dx))

        rotation_matrix = cv2.getRotationMatrix2D(eye_center, -angle, 1.0)
        rotated = cv2.warpAffine(
            prepared,
            rotation_matrix,
            (prepared.shape[1], prepared.shape[0]),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT,
        )

        x1, y1, x2, y2 = face_info.bbox.astype(np.float32)
        corners = np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            dtype=np.float32,
        )
        rotated_corners = cv2.transform(corners[None, :, :], rotation_matrix)[0]

        min_xy = rotated_corners.min(axis=0)
        max_xy = rotated_corners.max(axis=0)
        width = float(max_xy[0] - min_xy[0])
        height = float(max_xy[1] - min_xy[1])
        face_center = rotated_corners.mean(axis=0)

        crop_size = max(width, height) * (1.0 + (padding_ratio * 2.0))
        aligned_face = self.crop_square(rotated, face_center, crop_size)
        if aligned_face is None:
            return None, angle

        return aligned_face, angle

    def extract_embedding_from_crop(self, face_crop):
        if face_crop is None or face_crop.size == 0:
            return None

        rgb_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        face_pil = Image.fromarray(rgb_face)
        face_tensor = self.preprocess(face_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            embedding = self.recognizer(face_tensor)

        vector = embedding.cpu().numpy().flatten().astype(np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return None
        return vector / norm

    def process_image(self, image, require_single_face=True):
        prepared = self.prepare_image(image)
        if prepared is None:
            return FaceEmbeddingResult(
                status="INVALID_IMAGE",
                message="Image payload could not be processed.",
            )

        faces = self.detect_faces(prepared)
        if not faces:
            return FaceEmbeddingResult(
                status="NO_FACE_DETECTED",
                message="No face detected. Please keep one clear face inside the frame.",
            )

        if require_single_face and len(faces) != 1:
            return FaceEmbeddingResult(
                status="MULTIPLE_FACES",
                message="Multiple faces detected. Present exactly one face for recognition.",
                faces=faces,
            )

        primary_face = faces[0]
        aligned_face, angle = self.align_face(prepared, primary_face)
        if aligned_face is None:
            return FaceEmbeddingResult(
                status="ALIGNMENT_FAILED",
                message="Face was detected but could not be aligned correctly.",
                faces=faces,
            )

        primary_face.alignment_angle = float(angle)
        embedding = self.extract_embedding_from_crop(aligned_face)
        if embedding is None:
            return FaceEmbeddingResult(
                status="EMBEDDING_FAILED",
                message="Face was detected but embedding generation failed.",
                faces=faces,
                aligned_face=aligned_face,
            )

        return FaceEmbeddingResult(
            status="SUCCESS",
            message="Face embedding generated successfully.",
            embedding=embedding,
            faces=faces,
            aligned_face=aligned_face,
        )

    def generate_embedding(self, image, require_single_face=True):
        result = self.process_image(image, require_single_face=require_single_face)
        return result.embedding

    def calculate_similarity(self, embedding1, embedding2):
        if embedding1 is None or embedding2 is None:
            return 0.0

        emb1 = np.asarray(embedding1, dtype=np.float32).flatten()
        emb2 = np.asarray(embedding2, dtype=np.float32).flatten()
        if emb1.size == 0 or emb2.size == 0 or emb1.shape != emb2.shape:
            return 0.0

        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(np.dot(emb1, emb2) / (norm1 * norm2))

    def get_model_info(self):
        return {
            "model_type": self.model_type,
            "model_tag": "FaceNet-MTCNN-Aligned-512D",
            "embedding_size": self.embedding_size,
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "detector": self.detector_name,
            "alignment": self.alignment_name,
        }
