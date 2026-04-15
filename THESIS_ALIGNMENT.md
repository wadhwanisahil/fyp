# RegFace Thesis Alignment

This project has been upgraded to match the thesis methodology for:

`RegFace: An AI-Based Facial Recognition System for Automated Entry in Testing Centers`

## Thesis -> Implementation

1. Deep-learning recognition engine
   - Thesis claim: Face detection, feature extraction, and similarity matching are handled in the AI engine layer using FaceNet-based embeddings.
   - Implementation: [face_model.py](./face_model.py) now uses a deep-learning-only FaceNet pipeline with MTCNN detection, eye-based alignment, L2-normalized embeddings, and raw cosine similarity.

2. Standardized enrollment
   - Thesis claim: Enrollment captures multiple poses (front, left, right, up), validates data, generates embeddings, and stores them.
   - Implementation: [templates/register.html](./templates/register.html) keeps guided multi-pose capture while rejecting invalid captures. [app.py](./app.py) now requires at least 3 valid single-face embeddings before enrollment is accepted, then stores the averaged embedding.

3. Real-time verification
   - Thesis claim: The system continuously processes live frames, creates embeddings, compares them to stored embeddings, and makes access decisions.
   - Implementation: [app.py](./app.py) now performs top-1 and top-2 cosine matching, applies both threshold and margin checks, and returns `Verified`, `Unknown`, or `Ambiguous`.

4. Stable verification at entry points
   - Thesis claim: The gate camera continuously monitors candidates in real time.
   - Implementation: [verification_state.py](./verification_state.py) maintains a temporal buffer so the backend confirms identity only after stable agreement across multiple frames, preventing identity shuffling.

5. Model consistency and database integrity
   - Thesis claim: Facial embeddings are securely stored and reused during verification.
   - Implementation: [app.py](./app.py) now stores a model signature with each embedding and rebuilds legacy or mismatched embeddings from the original captured images before comparison.

## Updated Verification Rules

- Cosine similarity threshold: `> 0.65` (configurable with `FACE_MATCH_THRESHOLD`)
- Margin rule: `(top1 - top2) > 0.10`
- Temporal stability: `4 of last 5` frames by default
- Multiple faces: rejected
- No face: rejected
- Mixed embedding models: not compared

## Runtime Dependencies

The deep-learning pipeline requires:

- `torch`
- `torchvision`
- `Pillow`
- `facenet-pytorch`

Install them with:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Updated Output Contract

The verification API now returns:

```json
{
  "identity": "User Name",
  "confidence": 0.82,
  "status": "Verified"
}
```

It also includes stability and closest-match metadata so the frontend can show whether the system is still collecting stable frames or has flagged an ambiguous identity.
