#!/usr/bin/env python3
"""
FYP-REGFACE — Evaluation & Performance Analysis Pipeline
=========================================================
Task 1: Dataset Setup      – Enrolled users loaded from database.db
Task 2: Evaluation Logic   – Full pipeline: detect → align → embed → match
Task 3: Metric Calculation – Accuracy, FAR, FRR, EER (threshold sweep)
Task 4: Result Output      – Per-case table, failure log, CSV export
Task 5: Visualisation      – FAR/FRR curve, score distribution, accuracy chart
Task 6: Analysis           – Thesis-ready written discussion

Methodology
-----------
• Enrollment split  : image1 + image2 + image3  (3 of 4 captures per user)
• Genuine probe     : image4 of the same user   (held-out, not in enrollment)
• Impostor probes   : image4 of every other enrolled user  (N × (N-1) pairs)
• Decision rule     : threshold=0.65, margin=0.10  (mirrors production config)
• Threshold sweep   : 0.00 → 1.00  (pairwise scores only, no margin applied)

Usage:
    python evaluate.py

Override thresholds via environment variables:
    FACE_MATCH_THRESHOLD=0.65 FACE_MATCH_MARGIN=0.10 python evaluate.py
"""

import os
import sys
import csv
import json
import math
import pickle
import sqlite3
import warnings
from datetime import datetime

import numpy as np
import cv2

warnings.filterwarnings("ignore")

# ── Path wiring ───────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

DB_PATH     = os.path.join(SCRIPT_DIR, "database.db")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "eval_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Production thresholds (override via env vars) ─────────────────────────────
THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.65"))
MARGIN    = float(os.getenv("FACE_MATCH_MARGIN",    "0.10"))

# ── Optional matplotlib ───────────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")          # non-interactive; safe on servers with no display
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    PLOT = True
except ImportError:
    PLOT = False
    print("[INFO] matplotlib not installed — visualisations will be skipped.\n"
          "       Install via:  pip install matplotlib\n")

# ── Real recognition engine ────────────────────────────────────────────────────
print("[Init] Loading FaceNet / MTCNN model …")
from face_model import FaceRecognitionModel
MODEL = FaceRecognitionModel(model_type="FaceNet", device="cpu",
                             confidence_threshold=0.80)
print(f"       Model ready: {MODEL.get_model_info()['model_tag']}\n")

# ═════════════════════════════════════════════════════════════════════════════
# FORMATTING HELPERS
# ═════════════════════════════════════════════════════════════════════════════

SEP_MAJOR = "═" * 92
SEP_MINOR = "─" * 92


def fmt_pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _trunc(s: str, n: int) -> str:
    return s[:n] if len(s) > n else s


# ═════════════════════════════════════════════════════════════════════════════
# CORE HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def blob_to_frame(blob: bytes):
    """Decode a raw JPEG/PNG BLOB (bytes) → BGR numpy array, or None."""
    if not blob:
        return None
    arr = np.frombuffer(blob, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def aggregate(embeddings: list) -> np.ndarray:
    """Average multiple L2-unit embeddings and re-normalise to unit length."""
    vecs = [np.asarray(e, dtype=np.float32).flatten()
            for e in embeddings if e is not None]
    if not vecs:
        return None
    avg  = np.mean(np.stack(vecs), axis=0)
    norm = np.linalg.norm(avg)
    return (avg / norm).astype(np.float32) if norm > 0 else None


def cosine(a, b) -> float:
    """Cosine similarity between two vectors (handles un-normalised input)."""
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=np.float32).flatten()
    b = np.asarray(b, dtype=np.float32).flatten()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0


def embed_frame(frame) -> tuple:
    """
    Run the full FaceNet pipeline on a BGR frame.
    Returns (embedding: np.ndarray | None, status: str).
    """
    if frame is None:
        return None, "DECODE_FAILED"
    result = MODEL.process_image(frame, require_single_face=True)
    return result.embedding, result.status


# ═════════════════════════════════════════════════════════════════════════════
# TASK 1 — DATASET SETUP
# ═════════════════════════════════════════════════════════════════════════════

def load_enrolled_users() -> list:
    """
    Pull all enrolled users that have a stored face embedding from database.db.
    Returns list of user dicts with raw image BLOBs.
    """
    conn = sqlite3.connect(DB_PATH, timeout=10)
    cur  = conn.cursor()
    cur.execute("""
        SELECT id, name, lastname, email,
               image1, image2, image3, image4,
               face_embedding
        FROM   users
        WHERE  face_embedding IS NOT NULL
    """)
    rows = cur.fetchall()
    conn.close()

    users = []
    for (uid, name, last, email, i1, i2, i3, i4, _emb_blob) in rows:
        users.append({
            "id":    uid,
            "name":  f"{name} {last}".strip(),
            "email": email,
            "blobs": [i1, i2, i3, i4],   # raw image bytes in enrolment order
        })

    print(SEP_MAJOR)
    print("  TASK 1 — DATASET SETUP")
    print(SEP_MAJOR)
    print(f"  Database          : {DB_PATH}")
    print(f"  Enrolled users    : {len(users)}")
    for u in users:
        n_blobs = sum(1 for b in u["blobs"] if b is not None)
        print(f"    • {u['name']:<30} {u['email']:<35}  images={n_blobs}/4")
    print()
    return users


# ═════════════════════════════════════════════════════════════════════════════
# TASK 2 — EVALUATION LOGIC  (build gallery + probe set)
# ═════════════════════════════════════════════════════════════════════════════

def build_gallery_and_probes(users: list) -> tuple:
    """
    For each user:
        Enrollment embedding ← average(image1, image2, image3)
        Genuine probe        ← image4  (held-out)

    Returns:
        gallery  : list of gallery-entry dicts  {id, name, email, embedding, n_enrolled}
        probes   : list of probe dicts          {user_id, user_name, user_email, embedding}
        skipped  : list of user names that could not be processed
    """
    gallery = []
    probes  = []
    skipped = []

    print(SEP_MAJOR)
    print("  TASK 2 — BUILDING EVALUATION GALLERY")
    print(SEP_MAJOR)
    print("  Enrollment images : image1 + image2 + image3")
    print("  Genuine probe     : image4  (held-out)")
    print()

    for idx, u in enumerate(users, 1):
        uid, name, email = u["id"], u["name"], u["email"]
        blobs = u["blobs"]

        print(f"  [{idx:>2}/{len(users)}]  {name}  <{email}>")

        # ── Enrollment: images 0, 1, 2 (image1, image2, image3) ──────────────
        enroll_embs = []
        for img_idx in range(3):
            frame = blob_to_frame(blobs[img_idx])
            emb, status = embed_frame(frame)
            tag = "OK" if emb is not None else f"FAILED ({status})"
            print(f"           image{img_idx + 1} : {tag}")
            if emb is not None:
                enroll_embs.append(emb)

        if len(enroll_embs) < 2:
            print(f"           → SKIP: only {len(enroll_embs)} valid enrollment embedding(s)\n")
            skipped.append(name)
            continue

        enrollment_emb = aggregate(enroll_embs)
        gallery.append({
            "id":                    uid,
            "name":                  name,
            "email":                 email,
            "embedding":             enrollment_emb,
            "n_enrolled":            len(enroll_embs),
            "individual_embeddings": list(enroll_embs),  # kept for training-accuracy eval
        })

        # ── Probe: image 4 (index 3) ──────────────────────────────────────────
        probe_frame = blob_to_frame(blobs[3])
        probe_emb, probe_status = embed_frame(probe_frame)
        tag4 = "OK" if probe_emb is not None else f"FAILED ({probe_status})"
        print(f"           image4 (probe): {tag4}\n")

        if probe_emb is not None:
            probes.append({
                "user_id":    uid,
                "user_name":  name,
                "user_email": email,
                "embedding":  probe_emb,
            })

    print(f"  Gallery entries : {len(gallery)}")
    print(f"  Genuine probes  : {len(probes)}")
    if skipped:
        print(f"  Skipped users   : {', '.join(skipped)}")
    print()
    return gallery, probes, skipped


# ═════════════════════════════════════════════════════════════════════════════
# DECISION LOGIC  (mirrors app.py lines 2015–2054)
# ═════════════════════════════════════════════════════════════════════════════

def apply_decision(probe_emb, gallery: list,
                   threshold: float = THRESHOLD,
                   margin: float = MARGIN) -> dict:
    """
    Full production decision logic.

    Verified  → top1_score ≥ threshold  AND  (top1 - top2) ≥ margin
    Ambiguous → top1_score ≥ threshold  AND  (top1 - top2) < margin
    Unknown   → top1_score < threshold

    Returns dict:
        decision, top1, top2, top1_score, top2_score, margin_val, all_scores
    """
    scored = sorted(
        [{"entry": g, "score": cosine(probe_emb, g["embedding"])} for g in gallery],
        key=lambda x: x["score"],
        reverse=True,
    )

    top1 = scored[0] if scored else None
    top2 = scored[1] if len(scored) > 1 else None

    top1_score = float(top1["score"]) if top1 else 0.0
    top2_score = float(top2["score"]) if top2 else 0.0
    margin_val = (top1_score - top2_score) if top2 else top1_score

    if top1_score >= threshold and margin_val >= margin:
        decision = "Verified"
    elif top1_score >= threshold:
        decision = "Ambiguous"
    else:
        decision = "Unknown"

    return {
        "decision":   decision,
        "top1":       top1["entry"] if top1 else None,
        "top2":       top2["entry"] if top2 else None,
        "top1_score": top1_score,
        "top2_score": top2_score,
        "margin_val": margin_val,
        "all_scores": scored,
    }


# ═════════════════════════════════════════════════════════════════════════════
# TASK 3 — METRIC CALCULATION
# ═════════════════════════════════════════════════════════════════════════════

def run_genuine_tests(probes: list, gallery: list) -> list:
    """
    Test each genuine probe against the full gallery using the production
    threshold + margin decision rule.

    Outcome codes:
        TRUE_ACCEPT    – Verified as the correct user
        FALSE_REJECT   – Unknown (system rejected a legitimate user)
        AMBIGUOUS      – Threshold met but margin insufficient
        WRONG_IDENTITY – Verified as the wrong user (also a false accept)
    """
    records = []

    for p in probes:
        verdict = apply_decision(p["embedding"], gallery)

        correct_accept = (
            verdict["decision"] == "Verified"
            and verdict["top1"] is not None
            and verdict["top1"]["email"] == p["user_email"]
        )

        if correct_accept:
            outcome = "TRUE_ACCEPT"
        elif verdict["decision"] == "Unknown":
            outcome = "FALSE_REJECT"
        elif verdict["decision"] == "Ambiguous":
            outcome = "AMBIGUOUS"
        else:
            outcome = "WRONG_IDENTITY"   # Verified but as a different person

        records.append({
            "attempt_type":    "genuine",
            "true_email":      p["user_email"],
            "true_name":       p["user_name"],
            "predicted_email": verdict["top1"]["email"] if verdict["top1"] else None,
            "predicted_name":  verdict["top1"]["name"]  if verdict["top1"] else None,
            "decision":        verdict["decision"],
            "top1_score":      verdict["top1_score"],
            "top2_score":      verdict["top2_score"],
            "margin":          verdict["margin_val"],
            "outcome":         outcome,
        })

    return records


def run_impostor_tests(probes: list, gallery: list) -> list:
    """
    For each probe from user Y, perform a pairwise (1-to-1) similarity test
    against every gallery entry X where X ≠ Y.

    A False Accept occurs when similarity(Y_probe, X_enrollment) ≥ threshold.
    The margin rule is not applied here because this is a direct pairwise
    comparison (no second candidate to form a margin against).
    """
    records = []

    for p in probes:
        for g in gallery:
            if g["email"] == p["user_email"]:
                continue   # skip same-person entry

            sim = cosine(p["embedding"], g["embedding"])
            fa  = sim >= THRESHOLD

            records.append({
                "attempt_type":    "impostor",
                "true_email":      p["user_email"],
                "true_name":       p["user_name"],
                "predicted_email": g["email"],
                "predicted_name":  g["name"],
                "decision":        "Verified" if fa else "Rejected",
                "top1_score":      sim,
                "top2_score":      0.0,
                "margin":          0.0,
                "outcome":         "FALSE_ACCEPT" if fa else "TRUE_REJECT",
            })

    return records


def collect_pairwise_scores(probes: list, gallery: list) -> tuple:
    """
    Collect all pairwise cosine similarity scores for the threshold sweep.

    genuine_scores  : probe_Y  vs.  enrolled_Y  (same identity)
    impostor_scores : probe_Y  vs.  enrolled_X  (different identity, X ≠ Y)
    """
    genuine_scores  = []
    impostor_scores = []

    for p in probes:
        for g in gallery:
            sim = cosine(p["embedding"], g["embedding"])
            if g["email"] == p["user_email"]:
                genuine_scores.append(sim)
            else:
                impostor_scores.append(sim)

    return genuine_scores, impostor_scores


def compute_far_frr_sweep(genuine_scores: list,
                           impostor_scores: list,
                           steps: int = 200) -> tuple:
    """
    Sweep threshold from 0.0 to 1.0 and compute FAR / FRR at each point.
    Margin rule is NOT applied here (standard biometric threshold sweep).

    Returns:
        thresholds, far_vals, frr_vals  : np.ndarray
        eer                             : float
        eer_thresh                      : float
    """
    thresholds = np.linspace(0.0, 1.0, steps)
    gs  = np.array(genuine_scores)
    ims = np.array(impostor_scores)

    far_vals = np.array([np.mean(ims >= t) if len(ims) else 0.0 for t in thresholds])
    frr_vals = np.array([np.mean(gs  <  t) if len(gs)  else 0.0 for t in thresholds])

    diff      = np.abs(far_vals - frr_vals)
    eer_idx   = int(np.argmin(diff))
    eer       = float((far_vals[eer_idx] + frr_vals[eer_idx]) / 2.0)
    eer_thresh = float(thresholds[eer_idx])

    return thresholds, far_vals, frr_vals, eer, eer_thresh


def compute_metrics(genuine_records: list, impostor_records: list) -> dict:
    """Compute biometric performance metrics from evaluation records."""
    total_genuine  = len(genuine_records)
    total_impostor = len(impostor_records)

    true_accepts    = sum(1 for r in genuine_records  if r["outcome"] == "TRUE_ACCEPT")
    false_rejects   = sum(1 for r in genuine_records  if r["outcome"] in
                          ("FALSE_REJECT", "WRONG_IDENTITY"))
    ambiguous_count = sum(1 for r in genuine_records  if r["outcome"] == "AMBIGUOUS")
    wrong_identity  = sum(1 for r in genuine_records  if r["outcome"] == "WRONG_IDENTITY")
    false_accepts   = sum(1 for r in impostor_records if r["outcome"] == "FALSE_ACCEPT")
    true_rejects    = sum(1 for r in impostor_records if r["outcome"] == "TRUE_REJECT")

    accuracy = true_accepts  / total_genuine  if total_genuine  else 0.0
    far      = false_accepts / total_impostor if total_impostor else 0.0
    frr      = false_rejects / total_genuine  if total_genuine  else 0.0

    return {
        "total_genuine":    total_genuine,
        "total_impostor":   total_impostor,
        "true_accepts":     true_accepts,
        "false_rejects":    false_rejects,
        "ambiguous_count":  ambiguous_count,
        "wrong_identity":   wrong_identity,
        "false_accepts":    false_accepts,
        "true_rejects":     true_rejects,
        "accuracy":         accuracy,
        "far":              far,
        "frr":              frr,
    }


# ═════════════════════════════════════════════════════════════════════════════
# TRAINING ACCURACY  (evaluates on enrollment images themselves)
# ═════════════════════════════════════════════════════════════════════════════

def build_train_samples(gallery: list) -> list:
    """
    Collect the individual enrollment embeddings (image1, image2, image3) stored
    in each gallery entry during build_gallery_and_probes.

    Each (user, image_index) pair becomes one training sample — measuring how
    well the aggregated template can re-identify its own source images.
    """
    train_samples = []
    for g in gallery:
        for img_idx, emb in enumerate(g.get("individual_embeddings", []), 1):
            if emb is not None:
                train_samples.append({
                    "user_id":    g["id"],
                    "user_name":  g["name"],
                    "user_email": g["email"],
                    "image_idx":  img_idx,
                    "embedding":  emb,
                })
    return train_samples


def run_training_tests(train_samples: list, gallery: list) -> list:
    """
    Apply the production dual-threshold decision rule to each individual
    enrollment embedding compared against the full gallery of averaged templates.

    Outcome codes (same semantics as run_genuine_tests):
        TRUE_ACCEPT    – Verified as the correct user
        FALSE_REJECT   – Unknown  (system rejected its own enrollment image)
        AMBIGUOUS      – Threshold met, margin insufficient
        WRONG_IDENTITY – Verified as a different user
    """
    records = []
    for s in train_samples:
        verdict = apply_decision(s["embedding"], gallery)

        correct_accept = (
            verdict["decision"] == "Verified"
            and verdict["top1"] is not None
            and verdict["top1"]["email"] == s["user_email"]
        )

        if correct_accept:
            outcome = "TRUE_ACCEPT"
        elif verdict["decision"] == "Unknown":
            outcome = "FALSE_REJECT"
        elif verdict["decision"] == "Ambiguous":
            outcome = "AMBIGUOUS"
        else:
            outcome = "WRONG_IDENTITY"

        records.append({
            "split":           "train",
            "user_name":       s["user_name"],
            "user_email":      s["user_email"],
            "image_idx":       s["image_idx"],
            "decision":        verdict["decision"],
            "predicted_name":  verdict["top1"]["name"]  if verdict["top1"] else None,
            "predicted_email": verdict["top1"]["email"] if verdict["top1"] else None,
            "top1_score":      verdict["top1_score"],
            "top2_score":      verdict["top2_score"],
            "margin":          verdict["margin_val"],
            "outcome":         outcome,
        })
    return records


def compute_training_metrics(train_records: list) -> dict:
    """Compute accuracy statistics from training-set evaluation records."""
    total     = len(train_records)
    correct   = sum(1 for r in train_records if r["outcome"] == "TRUE_ACCEPT")
    ambiguous = sum(1 for r in train_records if r["outcome"] == "AMBIGUOUS")
    wrong     = sum(1 for r in train_records if r["outcome"] == "WRONG_IDENTITY")
    rejected  = sum(1 for r in train_records if r["outcome"] == "FALSE_REJECT")
    accuracy  = correct / total if total else 0.0
    return {
        "total":     total,
        "correct":   correct,
        "ambiguous": ambiguous,
        "wrong":     wrong,
        "rejected":  rejected,
        "accuracy":  accuracy,
    }


# ═════════════════════════════════════════════════════════════════════════════
# TASK 4 — RESULT OUTPUT
# ═════════════════════════════════════════════════════════════════════════════

def print_summary_banner(metrics: dict, eer: float, eer_thresh: float) -> None:
    print(SEP_MAJOR)
    print("  FYP-REGFACE  —  EVALUATION RESULTS SUMMARY")
    print(f"  Run date  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Model     : FaceNet / InceptionResnetV1 (VGGFace2 pretrained)  "
          f"·  512-D cosine similarity")
    print(f"  Threshold : {THRESHOLD}   |   Margin : {MARGIN}")
    print(SEP_MAJOR)
    print(f"  {'Metric':<40} {'Value':>12}")
    print(SEP_MINOR)
    print(f"  {'Total Genuine Attempts':<40} {metrics['total_genuine']:>12}")
    print(f"  {'Total Impostor Attempts (pairwise)':<40} {metrics['total_impostor']:>12}")
    print(SEP_MINOR)
    print(f"  {'True Accepts  (TA)':<40} {metrics['true_accepts']:>12}")
    print(f"  {'False Rejects (FR)':<40} {metrics['false_rejects']:>12}")
    print(f"  {'Ambiguous Cases':<40} {metrics['ambiguous_count']:>12}")
    print(f"  {'Wrong-Identity Accepts':<40} {metrics['wrong_identity']:>12}")
    print(f"  {'False Accepts (FA, pairwise)':<40} {metrics['false_accepts']:>12}")
    print(f"  {'True Rejects  (TR)':<40} {metrics['true_rejects']:>12}")
    print(SEP_MINOR)
    print(f"  {'Accuracy  (TA / Total Genuine)':<40} {fmt_pct(metrics['accuracy']):>12}")
    print(f"  {'FAR  (FA / Total Impostor Pairs)':<40} {fmt_pct(metrics['far']):>12}")
    print(f"  {'FRR  (FR / Total Genuine)':<40} {fmt_pct(metrics['frr']):>12}")
    print(f"  {'EER  (threshold sweep, no margin)':<40} "
          f"{fmt_pct(eer):>12}  (at threshold = {eer_thresh:.3f})")
    print(SEP_MAJOR)
    print()


def print_per_case_table(genuine_records: list, impostor_records: list) -> None:
    # ── Genuine ───────────────────────────────────────────────────────────────
    print(SEP_MAJOR)
    print("  PER-CASE RESULTS  —  GENUINE ATTEMPTS")
    print(SEP_MAJOR)
    hdr = (f"  {'#':<4} {'True Identity':<24} {'Decision':<11} "
           f"{'Top-1 Match':<24} {'Sim':>6} {'Margin':>8}  Outcome")
    print(hdr)
    print(SEP_MINOR)
    for i, r in enumerate(genuine_records, 1):
        pred = _trunc(r["predicted_name"] or "—", 23)
        tname = _trunc(r["true_name"], 23)
        print(f"  {i:<4} {tname:<24} {r['decision']:<11} {pred:<24}"
              f" {r['top1_score']:>6.4f} {r['margin']:>8.4f}  {r['outcome']}")
    print()

    # ── Impostor — False Accepts only ─────────────────────────────────────────
    fa_records = [r for r in impostor_records if r["outcome"] == "FALSE_ACCEPT"]
    print(SEP_MAJOR)
    print(f"  IMPOSTOR FALSE ACCEPTS  ({len(fa_records)} case(s))")
    print(SEP_MAJOR)
    if fa_records:
        hdr2 = (f"  {'#':<4} {'Probe (True Identity)':<26} "
                f"{'Matched Against':<26} {'Similarity':>10}  Outcome")
        print(hdr2)
        print(SEP_MINOR)
        for i, r in enumerate(fa_records, 1):
            tname = _trunc(r["true_name"],      25)
            pname = _trunc(r["predicted_name"], 25)
            print(f"  {i:<4} {tname:<26} {pname:<26} {r['top1_score']:>10.4f}  {r['outcome']}")
    else:
        print("  No false accepts at the operational threshold.")
    print()


def print_failure_log(genuine_records: list, impostor_records: list) -> None:
    fr_list = [r for r in genuine_records  if r["outcome"] == "FALSE_REJECT"]
    fa_list = [r for r in impostor_records if r["outcome"] == "FALSE_ACCEPT"]
    am_list = [r for r in genuine_records  if r["outcome"] == "AMBIGUOUS"]
    wi_list = [r for r in genuine_records  if r["outcome"] == "WRONG_IDENTITY"]

    print(SEP_MAJOR)
    print("  FAILURE & CONFUSION LOG")
    print(SEP_MAJOR)

    print(f"\n  FALSE REJECTS  [{len(fr_list)} case(s)]  — genuine user not verified (Unknown)")
    if fr_list:
        for r in fr_list:
            print(f"    → {r['true_name']:<28}  sim={r['top1_score']:.4f}  "
                  f"margin={r['margin']:.4f}")
    else:
        print("    (none)")

    print(f"\n  FALSE ACCEPTS  [{len(fa_list)} case(s)]  — impostor incorrectly matched")
    if fa_list:
        for r in fa_list:
            print(f"    → {r['true_name']:<24} falsely matched to "
                  f"{r['predicted_name']:<24}  sim={r['top1_score']:.4f}")
    else:
        print("    (none)")

    print(f"\n  AMBIGUOUS CASES  [{len(am_list)} case(s)]  — threshold met, margin insufficient")
    if am_list:
        for r in am_list:
            print(f"    → {r['true_name']:<28}  sim={r['top1_score']:.4f}  "
                  f"top2={r['top2_score']:.4f}  margin={r['margin']:.4f}")
    else:
        print("    (none)")

    print(f"\n  WRONG-IDENTITY  [{len(wi_list)} case(s)]  — verified as incorrect user")
    if wi_list:
        for r in wi_list:
            print(f"    → {r['true_name']:<24} identified as "
                  f"{r['predicted_name']:<24}  sim={r['top1_score']:.4f}")
    else:
        print("    (none)")
    print()


def save_csv(genuine_records: list, impostor_records: list) -> None:
    g_path = os.path.join(RESULTS_DIR, "eval_genuine.csv")
    g_fields = ["true_name", "true_email", "decision", "predicted_name",
                "predicted_email", "top1_score", "top2_score", "margin", "outcome"]
    with open(g_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=g_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(genuine_records)

    i_path = os.path.join(RESULTS_DIR, "eval_impostor.csv")
    i_fields = ["true_name", "true_email", "predicted_name",
                "predicted_email", "top1_score", "outcome"]
    with open(i_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=i_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(impostor_records)

    print(f"  [CSV] {g_path}")
    print(f"  [CSV] {i_path}")


def print_train_test_accuracy_banner(
        train_metrics: dict,
        test_metrics:  dict,
        test_far:      float,
        test_frr:      float,
        n_users:       int,
) -> None:
    """Prints a side-by-side training vs. testing accuracy summary."""
    print(SEP_MAJOR)
    print("  TRAINING vs. TESTING ACCURACY  —  DETAILED SUMMARY")
    print(f"  Run date  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Model     : FaceNet / InceptionResnetV1 (VGGFace2)  ·  512-D cosine")
    print(f"  Threshold : {THRESHOLD}   |   Margin : {MARGIN}")
    print(f"  Users     : {n_users}   |   "
          f"Train samples : {train_metrics['total']}   |   "
          f"Test samples  : {test_metrics['total_genuine']}")
    print(SEP_MAJOR)
    col_w = 18
    print(f"  {'Metric':<46} {'Training':>{col_w}} {'Testing':>{col_w}}")
    print(SEP_MINOR)
    print(f"  {'Total Samples':<46} "
          f"{train_metrics['total']:>{col_w}} "
          f"{test_metrics['total_genuine']:>{col_w}}")
    print(f"  {'True Accepts (correct)':<46} "
          f"{train_metrics['correct']:>{col_w}} "
          f"{test_metrics['true_accepts']:>{col_w}}")
    print(f"  {'Ambiguous Cases':<46} "
          f"{train_metrics['ambiguous']:>{col_w}} "
          f"{test_metrics['ambiguous_count']:>{col_w}}")
    print(f"  {'Wrong-Identity Accepts':<46} "
          f"{train_metrics['wrong']:>{col_w}} "
          f"{test_metrics['wrong_identity']:>{col_w}}")
    print(f"  {'False Rejects (Unknown)':<46} "
          f"{train_metrics['rejected']:>{col_w}} "
          f"{test_metrics['false_rejects']:>{col_w}}")
    print(SEP_MINOR)
    print(f"  {'Accuracy  (TA / Total Samples)':<46} "
          f"{fmt_pct(train_metrics['accuracy']):>{col_w}} "
          f"{fmt_pct(test_metrics['accuracy']):>{col_w}}")
    print(f"  {'FAR  (test set only)':<46} "
          f"{'—':>{col_w}} "
          f"{fmt_pct(test_far):>{col_w}}")
    print(f"  {'FRR  (test set only)':<46} "
          f"{'—':>{col_w}} "
          f"{fmt_pct(test_frr):>{col_w}}")
    print(SEP_MAJOR)
    print()


def save_detailed_summary_json(
        train_metrics: dict,
        test_metrics:  dict,
        test_far:      float,
        test_frr:      float,
        eer:           float,
        eer_thresh:    float,
        n_users:       int,
) -> None:
    """Save eval_detailed_summary.json — structured academic output."""
    payload = {
        "timestamp": datetime.now().isoformat(),
        "configuration": {
            "threshold":     THRESHOLD,
            "margin":        MARGIN,
            "model":         "FaceNet InceptionResnetV1 (VGGFace2 pretrained)",
            "embedding_dim": 512,
        },
        "dataset": {
            "total_users":         n_users,
            "total_train_samples": train_metrics["total"],
            "total_test_samples":  test_metrics["total_genuine"],
        },
        "training_accuracy": round(train_metrics["accuracy"] * 100, 4),
        "testing_accuracy":  round(test_metrics["accuracy"]  * 100, 4),
        "far":               round(test_far  * 100, 4),
        "frr":               round(test_frr  * 100, 4),
        "eer":               round(eer       * 100, 4),
        "eer_threshold":     round(eer_thresh,       4),
        "train_detail": {
            "total":     train_metrics["total"],
            "correct":   train_metrics["correct"],
            "ambiguous": train_metrics["ambiguous"],
            "wrong":     train_metrics["wrong"],
            "rejected":  train_metrics["rejected"],
        },
        "test_detail": {
            "total_genuine":   test_metrics["total_genuine"],
            "total_impostor":  test_metrics["total_impostor"],
            "true_accepts":    test_metrics["true_accepts"],
            "false_rejects":   test_metrics["false_rejects"],
            "ambiguous_count": test_metrics["ambiguous_count"],
            "wrong_identity":  test_metrics["wrong_identity"],
            "false_accepts":   test_metrics["false_accepts"],
            "true_rejects":    test_metrics["true_rejects"],
        },
    }
    path = os.path.join(RESULTS_DIR, "eval_detailed_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"  [JSON] {path}")


def save_train_test_csv(train_records: list, test_records: list) -> None:
    """Save per-case CSVs for training and testing splits separately."""
    train_path = os.path.join(RESULTS_DIR, "train_results.csv")
    train_fields = [
        "user_name", "user_email", "image_idx",
        "decision", "predicted_name", "predicted_email",
        "top1_score", "top2_score", "margin", "outcome",
    ]
    with open(train_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=train_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(train_records)
    print(f"  [CSV]  {train_path}")

    test_path  = os.path.join(RESULTS_DIR, "test_results.csv")
    test_fields = [
        "true_name", "true_email",
        "decision", "predicted_name", "predicted_email",
        "top1_score", "top2_score", "margin", "outcome",
    ]
    with open(test_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=test_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(test_records)
    print(f"  [CSV]  {test_path}")


# ═════════════════════════════════════════════════════════════════════════════
# TASK 5 — VISUALISATIONS
# ═════════════════════════════════════════════════════════════════════════════

def _save(fig, name: str) -> None:
    out = os.path.join(RESULTS_DIR, name)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  [Plot] {out}")


def plot_far_frr_curve(thresholds, far_vals, frr_vals,
                        eer: float, eer_thresh: float) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(thresholds, far_vals * 100, color="#e74c3c", linewidth=2,
            label="FAR  (False Accept Rate)")
    ax.plot(thresholds, frr_vals * 100, color="#3498db", linewidth=2,
            label="FRR  (False Reject Rate)")
    ax.axvline(THRESHOLD, linestyle="--", color="#27ae60", linewidth=1.5,
               label=f"Operational threshold = {THRESHOLD}")
    ax.axvline(eer_thresh, linestyle=":", color="#9b59b6", linewidth=1.5,
               label=f"EER threshold ≈ {eer_thresh:.3f}  (EER = {eer * 100:.2f}%)")
    ax.scatter([eer_thresh], [eer * 100], color="#9b59b6", zorder=6, s=80)

    ax.set_xlabel("Similarity Threshold", fontsize=12)
    ax.set_ylabel("Error Rate (%)", fontsize=12)
    ax.set_title("FYP-REGFACE:  FAR vs. FRR — Threshold Sweep",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.set_xlim(0, 1)
    ax.set_ylim(-2, 105)
    _save(fig, "far_frr_curve.png")


def plot_score_distributions(genuine_scores: list,
                              impostor_scores: list) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(0.0, 1.0, 40)
    ax.hist(genuine_scores,  bins=bins, alpha=0.65, color="#27ae60",
            label="Genuine  (same user)",   edgecolor="white", density=True)
    ax.hist(impostor_scores, bins=bins, alpha=0.65, color="#e74c3c",
            label="Impostor (different user)", edgecolor="white", density=True)
    ax.axvline(THRESHOLD, linestyle="--", color="#2c3e50", linewidth=1.5,
               label=f"Threshold = {THRESHOLD}")

    ax.set_xlabel("Cosine Similarity Score", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("FYP-REGFACE:  Genuine vs. Impostor Score Distribution",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.45)
    _save(fig, "score_distribution.png")


def plot_accuracy_chart(metrics: dict, eer: float) -> None:
    labels = ["Accuracy", "FAR", "FRR", "EER"]
    values = [
        metrics["accuracy"] * 100,
        metrics["far"]      * 100,
        metrics["frr"]      * 100,
        eer                 * 100,
    ]
    colors = ["#2ecc71", "#e74c3c", "#3498db", "#9b59b6"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor="white")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.0,
                f"{val:.2f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylabel("Percentage (%)", fontsize=12)
    ax.set_title("FYP-REGFACE:  Performance Metrics at Operational Threshold",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.axhline(100, linestyle="--", color="grey", linewidth=0.8, alpha=0.4)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    _save(fig, "accuracy_chart.png")


def plot_per_user_accuracy(genuine_records: list) -> None:
    user_data: dict = {}
    for r in genuine_records:
        name = r["true_name"]
        if name not in user_data:
            user_data[name] = {"ta": 0, "total": 0}
        user_data[name]["total"] += 1
        if r["outcome"] == "TRUE_ACCEPT":
            user_data[name]["ta"] += 1

    names = list(user_data.keys())
    rates = [100.0 * user_data[n]["ta"] / user_data[n]["total"] for n in names]

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.4), 5))
    bars = ax.bar(names, rates, color="#3498db", edgecolor="white")
    for bar, val in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{val:.0f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylabel("True Accept Rate (%)", fontsize=12)
    ax.set_xlabel("Enrolled User", fontsize=12)
    ax.set_title("FYP-REGFACE:  Per-User Genuine Acceptance Rate",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.axhline(100, linestyle="--", color="grey", linewidth=0.8, alpha=0.4)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=20, ha="right")
    _save(fig, "per_user_accuracy.png")


def plot_similarity_heatmap(probes: list, gallery: list) -> None:
    """Cross-user similarity heatmap (probe rows × gallery columns)."""
    n = len(probes)
    m = len(gallery)
    if n == 0 or m == 0:
        return

    matrix = np.zeros((n, m))
    row_labels = [p["user_name"] for p in probes]
    col_labels = [g["name"] for g in gallery]

    for i, p in enumerate(probes):
        for j, g in enumerate(gallery):
            matrix[i, j] = cosine(p["embedding"], g["embedding"])

    fig, ax = plt.subplots(figsize=(max(7, m * 1.1), max(5, n * 0.9)))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="Cosine Similarity")

    ax.set_xticks(range(m))
    ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(n))
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_xlabel("Gallery (Enrollment)", fontsize=11)
    ax.set_ylabel("Probe (Held-out Image)", fontsize=11)
    ax.set_title("FYP-REGFACE:  Pairwise Cosine Similarity Heatmap\n"
                 "(diagonal = genuine, off-diagonal = impostor)",
                 fontsize=12, fontweight="bold")

    # Annotate each cell
    for i in range(n):
        for j in range(m):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="black")

    # Draw threshold contour line indicator in colorbar region
    ax.axhline(-0.5, color="white", linewidth=0.5)
    _save(fig, "similarity_heatmap.png")


def plot_train_vs_test_accuracy(
        train_acc: float,
        test_acc:  float,
        test_far:  float,
        test_frr:  float,
) -> None:
    """Side-by-side bar chart: Training Accuracy vs Testing Accuracy, and FAR/FRR."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel — accuracy comparison
    ax1 = axes[0]
    labels1 = ["Training\nAccuracy", "Testing\nAccuracy"]
    values1 = [train_acc * 100, test_acc * 100]
    colors1 = ["#2ecc71", "#3498db"]
    bars1 = ax1.bar(labels1, values1, color=colors1, width=0.45, edgecolor="white")
    for bar, val in zip(bars1, values1):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 1.2,
                 f"{val:.2f}%",
                 ha="center", va="bottom", fontsize=13, fontweight="bold")
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Accuracy (%)", fontsize=12)
    ax1.set_title("Training vs. Testing Accuracy", fontsize=13, fontweight="bold")
    ax1.axhline(100, linestyle="--", color="grey", linewidth=0.8, alpha=0.4)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

    # Right panel — test-set error rates
    ax2 = axes[1]
    labels2 = ["FAR\n(Test Set)", "FRR\n(Test Set)"]
    values2 = [test_far * 100, test_frr * 100]
    colors2 = ["#e74c3c", "#9b59b6"]
    bars2 = ax2.bar(labels2, values2, color=colors2, width=0.45, edgecolor="white")
    for bar, val in zip(bars2, values2):
        label_y = bar.get_height() + 1.0 if bar.get_height() > 2 else 1.0
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 label_y,
                 f"{val:.2f}%",
                 ha="center", va="bottom", fontsize=13, fontweight="bold")
    max_err = max(values2) if max(values2) > 0 else 10
    ax2.set_ylim(0, max(max_err * 1.35 + 4, 15))
    ax2.set_ylabel("Error Rate (%)", fontsize=12)
    ax2.set_title("Test-Set FAR & FRR", fontsize=13, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("FYP-REGFACE  ·  Split Evaluation Summary  "
                 f"(threshold={THRESHOLD}, margin={MARGIN})",
                 fontsize=13, fontweight="bold", y=1.02)
    _save(fig, "train_vs_test_accuracy.png")


# ═════════════════════════════════════════════════════════════════════════════
# TASK 6 — THESIS-READY ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

def generate_analysis(metrics: dict, genuine_records: list,
                       impostor_records: list, eer: float, eer_thresh: float,
                       genuine_scores: list, impostor_scores: list) -> str:

    n_users    = len(set(r["true_email"] for r in genuine_records))
    n_genuine  = metrics["total_genuine"]
    n_impostor = metrics["total_impostor"]

    fa_cases = [r for r in impostor_records if r["outcome"] == "FALSE_ACCEPT"]
    fr_cases = [r for r in genuine_records  if r["outcome"] == "FALSE_REJECT"]
    am_cases = [r for r in genuine_records  if r["outcome"] == "AMBIGUOUS"]
    wi_cases = [r for r in genuine_records  if r["outcome"] == "WRONG_IDENTITY"]

    gs_mean = float(np.mean(genuine_scores))  if genuine_scores  else 0.0
    gs_std  = float(np.std(genuine_scores))   if genuine_scores  else 0.0
    is_mean = float(np.mean(impostor_scores)) if impostor_scores else 0.0
    is_std  = float(np.std(impostor_scores))  if impostor_scores else 0.0

    # ── FAR narrative ─────────────────────────────────────────────────────────
    if not fa_cases:
        far_analysis = (
            f"The system recorded a FAR of {fmt_pct(metrics['far'])} at the operational "
            f"threshold of {THRESHOLD}, indicating that none of the {n_impostor} cross-user "
            f"impostor comparisons produced a similarity score at or above the threshold. "
            f"This outcome reflects the discriminative power of the 512-dimensional FaceNet "
            f"embedding space: inter-class (between-person) cosine similarity scores "
            f"(mean = {is_mean:.4f}, std = {is_std:.4f}) consistently fell below the decision "
            f"boundary. While this result is encouraging, the small evaluation cohort of "
            f"{n_users} users limits the statistical generalisability of the FAR estimate. "
            f"Real-world deployment with a larger, more phenotypically diverse population — "
            f"including visually similar individuals — would yield a more conservative and "
            f"reliable FAR estimate. High-security deployments should supplement this evaluation "
            f"with a dedicated external impostor cohort (i.e., faces not enrolled in the system)."
        )
    else:
        fa_names = "; ".join(
            f"{r['true_name']} → matched as {r['predicted_name']} "
            f"(sim={r['top1_score']:.4f})"
            for r in fa_cases
        )
        far_analysis = (
            f"The system produced a FAR of {fmt_pct(metrics['far'])} at threshold {THRESHOLD}, "
            f"corresponding to {len(fa_cases)} false accept(s) across {n_impostor} impostor "
            f"comparison(s). Affected case(s): {fa_names}. False accepts arise when the "
            f"inter-class cosine distance between two individuals falls below the threshold gap, "
            f"commonly due to (a) phenotypic similarity (shared skin tone, facial geometry, or "
            f"lighting artefacts), (b) atypical enrollment images producing near-boundary "
            f"embeddings, or (c) inherent compactness limitations of the embedding space in "
            f"regions populated by visually similar subjects. The pairwise impostor score "
            f"distribution (mean = {is_mean:.4f}, std = {is_std:.4f}) shows that most impostor "
            f"scores are well below the threshold; the false accepts correspond to outlier scores "
            f"near the tail of that distribution. Raising the operational threshold would "
            f"eliminate these, but at the cost of increased FRR — a trade-off discussed in "
            f"Section 4.6 (Threshold Tuning)."
        )

    # ── FRR narrative ─────────────────────────────────────────────────────────
    if not fr_cases:
        frr_analysis = (
            f"The FRR of {fmt_pct(metrics['frr'])} indicates that every genuine held-out "
            f"probe (image4) produced a similarity score above the threshold when compared "
            f"against its own enrollment embedding. The intra-class (within-person) score "
            f"distribution (mean = {gs_mean:.4f}, std = {gs_std:.4f}) demonstrates strong "
            f"consistency between the enrollment captures (images 1–3) and the held-out "
            f"probe (image 4), which is expected given that all captures were made in the "
            f"same controlled session. "
            + (
                f"Note that {len(am_cases)} probe(s) were classified as Ambiguous: the "
                f"similarity threshold was technically met but the top-1 / top-2 separation "
                f"margin was below {MARGIN}. These cases represent near-boundary embeddings "
                f"where the system correctly withholds a confident 'Verified' decision rather "
                f"than risking a wrong-identity accept. "
                if am_cases else ""
            )
            + f"In real-world operation, FRR is expected to be higher due to natural variation "
              f"across sessions: changes in illumination, pose, facial hair, glasses, aging, "
              f"or low-quality webcam captures can shift embeddings enough to fall below the "
              f"threshold. A lower threshold (e.g., 0.55–0.60) would reduce this real-world FRR "
              f"at the cost of an elevated FAR."
        )
    else:
        fr_names = ", ".join(r["true_name"] for r in fr_cases)
        frr_analysis = (
            f"The FRR of {fmt_pct(metrics['frr'])} corresponds to {len(fr_cases)} genuine "
            f"probe(s) that were rejected (classified as Unknown): {fr_names}. False rejects "
            f"occur when the probe embedding deviates beyond the threshold boundary from the "
            f"enrollment embedding. Likely causes include: (a) lighting mismatch between "
            f"enrollment and probe captures, (b) partial occlusion or unusual expression in "
            f"image4, (c) MTCNN detecting a slightly different face crop than used during "
            f"enrollment, resulting in a shifted embedding, or (d) suboptimal image quality "
            f"in the held-out capture. The intra-class score distribution "
            f"(mean = {gs_mean:.4f}, std = {gs_std:.4f}) reveals the spread in within-person "
            f"similarity. Additionally, {len(am_cases)} probe(s) were classified as Ambiguous, "
            f"indicating that the threshold was technically crossed but the margin between the "
            f"top-1 and top-2 candidate was below {MARGIN}. These near-boundary probes represent "
            f"a decision zone where the system correctly abstains from committing to a Verified "
            f"or Unknown verdict."
        )

    # ── Threshold analysis ─────────────────────────────────────────────────────
    threshold_analysis = (
        f"The threshold sweep (Figure 2) reveals the fundamental FAR–FRR trade-off inherent "
        f"to any threshold-based biometric system. At the operational setting of {THRESHOLD}, "
        f"the system is calibrated towards security (lower FAR) rather than convenience "
        f"(lower FRR). The Equal Error Rate (EER) crossing occurs at threshold ≈ {eer_thresh:.3f}, "
        f"where FAR ≈ FRR ≈ {fmt_pct(eer)}. This represents the mathematically balanced "
        f"operating point and is a standard single-number summary of biometric system performance "
        f"independent of the chosen threshold.\n\n"
        f"If the threshold is lowered (e.g., to 0.55), the FRR decreases (fewer genuine users "
        f"are rejected), but the FAR rises (more impostors are accepted). Conversely, raising "
        f"the threshold (e.g., to 0.75) virtually eliminates false accepts but may produce "
        f"frequent false rejects under real-world variability. For the intended deployment "
        f"context (examination / registration hall authentication where security is paramount), "
        f"the current threshold of {THRESHOLD} with the additional margin guard is appropriate. "
        f"Threshold tuning should be revisited once a larger and more diverse evaluation dataset "
        f"is available, as the EER and operational-point metrics computed here are based on a "
        f"cohort of {n_users} users."
    )

    # ── Margin analysis ────────────────────────────────────────────────────────
    margin_analysis = (
        f"The margin rule (top-1 score − top-2 score ≥ {MARGIN}) functions as a second-level "
        f"confidence gate that prevents ambiguous embedding-space configurations from silently "
        f"producing incorrect verdicts. In a gallery with {n_users} enrolled identities, the "
        f"cosine similarity landscape can contain near-tie regions where a probe embedding lies "
        f"close to the midpoint between two enrolled templates — for example, a probe with "
        f"top-1 = 0.67 and top-2 = 0.66 crosses the {THRESHOLD} threshold but with a margin "
        f"of only 0.01, meaning the system is effectively undecided between two candidates. "
        f"Without the margin rule, such cases would be silently verified with very low "
        f"confidence.\n\n"
        f"This evaluation recorded {len(am_cases)} Ambiguous case(s), demonstrating that the "
        f"margin rule actively intercepts borderline decisions. These cases are neither false "
        f"accepts nor false rejects in the traditional sense; they are instead flagged for "
        f"human review, making the system more transparent than a binary accept/reject "
        f"mechanism. The current margin of {MARGIN} was chosen empirically. A tighter margin "
        f"(e.g., 0.15) would produce more Ambiguous outputs, reducing wrong-identity accepts "
        f"at the cost of more cases requiring manual review. A looser margin (e.g., 0.05) "
        f"would allow more borderline cases to pass through, potentially increasing the "
        f"wrong-identity accept rate."
    )

    # ── Temporal smoothing analysis ────────────────────────────────────────────
    temporal_analysis = (
        f"The production system incorporates a TemporalVerificationBuffer that requires "
        f"4 out of 5 consecutive video frames to converge on the same Verified identity "
        f"before emitting a stable verdict. This mechanism was not directly exercised in the "
        f"current single-image evaluation (each probe is one still frame), so its effects are "
        f"characterised analytically.\n\n"
        f"The temporal buffer addresses two classes of error that are irreducible at the "
        f"single-frame level:\n\n"
        f"  (a) Transient false accepts: A single anomalous frame — caused by motion blur, "
        f"specular glare, a bystander entering the frame, or a JPEG compression artefact — "
        f"may produce a similarity spike above the threshold. By requiring 4/5 consecutive "
        f"matching frames, the buffer suppresses such one-off events without any modification "
        f"to the underlying threshold.\n\n"
        f"  (b) Premature verification: The system prevents committing to a Verified verdict "
        f"before the subject has settled into a stable frontal pose. A user turning their head "
        f"or adjusting position will interrupt the required streak and reset the vote count, "
        f"ensuring that the verification is based on a period of stable face-camera alignment.\n\n"
        f"The 80% majority consensus (4/5 votes) represents a deliberate trade-off between "
        f"stability (requiring more frames) and latency (time to first verdict). At a typical "
        f"webcam frame rate of 15–30 fps, 5 frames correspond to 0.17–0.33 seconds, making "
        f"the latency imperceptible to the user under normal conditions. However, in fast-"
        f"moving or crowded environments where a stable pose cannot be maintained across 5 "
        f"consecutive frames, the buffer may repeatedly reset, effectively producing a "
        f"practical false reject. A dedicated video-based evaluation — presenting subjects "
        f"under controlled and realistic conditions — would provide empirical evidence of "
        f"the buffer's impact on the operational FAR and FRR."
    )

    # ── Strengths and limitations ──────────────────────────────────────────────
    strengths_and_limits = (
        f"Strengths\n"
        f"─────────\n"
        f"  • High genuine acceptance rate of {fmt_pct(metrics['accuracy'])} demonstrates that "
        f"FaceNet embeddings generalise well within the same controlled capture session.\n"
        f"  • FAR of {fmt_pct(metrics['far'])} indicates strong inter-class separation in the "
        f"512-D embedding space for the enrolled population.\n"
        f"  • The three-class output (Verified / Ambiguous / Unknown) is more informative than "
        f"binary accept/reject systems, enabling supervised manual review for edge cases.\n"
        f"  • The margin rule prevents borderline near-tie decisions from being silently "
        f"accepted, providing a human-readable 'Ambiguous' signal that prompts manual review.\n"
        f"  • Eye-based geometric alignment normalises head tilt, reducing pose sensitivity "
        f"and improving intra-class embedding consistency.\n\n"
        f"Limitations\n"
        f"───────────\n"
        f"  • Small evaluation cohort ({n_users} users) limits statistical generalisability. "
        f"A robust biometric evaluation requires a minimum of 50–100 subjects.\n"
        f"  • All enrollment and probe images were captured in the same controlled session; "
        f"the natural variation expected in real deployment (lighting changes, aging, "
        f"accessories) is not represented.\n"
        f"  • No truly external impostor cohort was used. All impostor pairs are formed from "
        f"enrolled users, which may underestimate the FAR against unseen faces.\n"
        f"  • Temporal smoothing was not directly evaluated; its impact on FAR and FRR under "
        f"live-video conditions remains to be measured empirically.\n"
        f"  • The system operates on CPU; GPU deployment would significantly reduce inference "
        f"latency, which is important for queue-based scenarios (exam halls, entry points)."
    )

    run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return f"""
{'═' * 92}
  FYP-REGFACE — RESULTS & DISCUSSION
  Thesis chapter: Evaluation & Performance Analysis
  Generated: {run_ts}
{'═' * 92}

4.1  System Configuration
──────────────────────────
The evaluation was conducted on the FYP-REGFACE facial recognition system using its
production configuration: FaceNet (InceptionResnetV1, VGGFace2 pretrained weights,
512-D embeddings), MTCNN face detection (confidence threshold ≥ 0.80,
min_face_size = 40 px), eye-based geometric face alignment, and cosine similarity
matching.  The operational decision rule enforces two criteria simultaneously:

    (i)  Top-1 similarity score ≥ {THRESHOLD}    (identity threshold)
    (ii) Top-1 − Top-2 score margin ≥ {MARGIN}  (disambiguation margin)

A probe is classified as Verified only when both (i) and (ii) hold.  A score
satisfying (i) but not (ii) is labelled Ambiguous.  A score below (i) is Unknown.


4.2  Dataset and Evaluation Methodology
────────────────────────────────────────
The evaluation employed a held-out split of the enrolled database.  For each of the
{n_users} enrolled users, images 1–3 were used to construct the enrollment embedding
(average of individual embeddings, L2-renormalised), and image 4 was withheld as the
genuine probe.  This produced {n_genuine} genuine test pair(s).  Impostor pairs were
formed by cross-matching each probe against every other enrolled user's template,
yielding {n_impostor} pairwise impostor comparison(s).


4.3  Quantitative Results
──────────────────────────
┌────────────────────────────────────────────────────────────────────┐
│  Metric                                  Value                     │
├────────────────────────────────────────────────────────────────────┤
│  Accuracy  (TA / Total Genuine)          {fmt_pct(metrics['accuracy']):>10}                │
│  False Accept Rate (FAR)                 {fmt_pct(metrics['far']):>10}                │
│  False Reject Rate (FRR)                 {fmt_pct(metrics['frr']):>10}                │
│  Equal Error Rate  (EER, no margin)      {fmt_pct(eer):>10}   @ t = {eer_thresh:.3f}     │
├────────────────────────────────────────────────────────────────────┤
│  True Accepts  (TA)                      {metrics['true_accepts']:>10}                │
│  False Rejects (FR)                      {metrics['false_rejects']:>10}                │
│  Ambiguous Cases                         {metrics['ambiguous_count']:>10}                │
│  Wrong-Identity Accepts                  {metrics['wrong_identity']:>10}                │
│  False Accepts (FA, pairwise)            {metrics['false_accepts']:>10}                │
│  True Rejects  (TR)                      {metrics['true_rejects']:>10}                │
├────────────────────────────────────────────────────────────────────┤
│  Genuine  score  mean / std              {gs_mean:.4f}  /  {gs_std:.4f}            │
│  Impostor score  mean / std              {is_mean:.4f}  /  {is_std:.4f}            │
└────────────────────────────────────────────────────────────────────┘


4.4  Analysis of False Accept Rate (FAR)
──────────────────────────────────────────
{far_analysis}


4.5  Analysis of False Reject Rate (FRR)
──────────────────────────────────────────
{frr_analysis}


4.6  Effect of Threshold Tuning
─────────────────────────────────
{threshold_analysis}


4.7  Effect of the Margin Rule
─────────────────────────────────
{margin_analysis}


4.8  Effect of Temporal Smoothing
───────────────────────────────────
{temporal_analysis}


4.9  Strengths and Limitations
────────────────────────────────
{strengths_and_limits}

{'═' * 92}
"""


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print()
    print(SEP_MAJOR)
    print("  FYP-REGFACE  —  Evaluation & Performance Analysis Pipeline")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Threshold = {THRESHOLD}   Margin = {MARGIN}")
    print(SEP_MAJOR)
    print()

    # ── Task 1: Load enrolled users ────────────────────────────────────────────
    users = load_enrolled_users()
    if len(users) < 2:
        print("[ERROR] Fewer than 2 enrolled users found. "
              "Impostor testing requires at least 2 enrolled identities.")
        sys.exit(1)

    # ── Task 2: Build gallery and probe set ────────────────────────────────────
    gallery, probes, skipped = build_gallery_and_probes(users)
    if len(gallery) < 2:
        print("[ERROR] Fewer than 2 valid gallery entries. Cannot run evaluation.")
        sys.exit(1)
    if not probes:
        print("[ERROR] No genuine probes could be generated. Cannot run evaluation.")
        sys.exit(1)

    # ── Task 3: Compute scores and metrics ─────────────────────────────────────
    print(SEP_MAJOR)
    print("  TASK 3 — METRIC CALCULATION")
    print(SEP_MAJOR)

    print("  Collecting pairwise similarity scores …")
    genuine_scores, impostor_scores = collect_pairwise_scores(probes, gallery)
    print(f"    Genuine  pairs : {len(genuine_scores)}"
          + (f"   mean={np.mean(genuine_scores):.4f}  std={np.std(genuine_scores):.4f}"
             if genuine_scores else ""))
    print(f"    Impostor pairs : {len(impostor_scores)}"
          + (f"   mean={np.mean(impostor_scores):.4f}  std={np.std(impostor_scores):.4f}"
             if impostor_scores else ""))
    print()

    print("  Running genuine attempt tests …")
    genuine_records  = run_genuine_tests(probes, gallery)
    print(f"    {len(genuine_records)} genuine attempt(s) evaluated\n")

    print("  Running impostor attempt tests …")
    impostor_records = run_impostor_tests(probes, gallery)
    print(f"    {len(impostor_records)} impostor pair(s) evaluated\n")

    metrics = compute_metrics(genuine_records, impostor_records)

    print("  Building training samples from enrollment embeddings …")
    train_samples = build_train_samples(gallery)
    print(f"    {len(train_samples)} individual enrollment image(s) to evaluate\n")

    print("  Running training accuracy tests …")
    train_records = run_training_tests(train_samples, gallery)
    train_metrics = compute_training_metrics(train_records)
    print(f"    Training Accuracy : {fmt_pct(train_metrics['accuracy'])}"
          f"  ({train_metrics['correct']}/{train_metrics['total']} correct)\n")

    print("  Computing EER via threshold sweep …")
    thresholds, far_vals, frr_vals, eer, eer_thresh = compute_far_frr_sweep(
        genuine_scores, impostor_scores
    )
    print(f"    EER = {fmt_pct(eer)}  at threshold = {eer_thresh:.3f}\n")

    # ── Task 4: Print results ──────────────────────────────────────────────────
    print(SEP_MAJOR)
    print("  TASK 4 — RESULT OUTPUT")
    print(SEP_MAJOR)
    print()
    print_summary_banner(metrics, eer, eer_thresh)
    print_per_case_table(genuine_records, impostor_records)
    print_failure_log(genuine_records, impostor_records)

    n_users_eval = len(set(g["email"] for g in gallery))
    print_train_test_accuracy_banner(
        train_metrics, metrics, metrics["far"], metrics["frr"], n_users_eval
    )

    print("  Saving CSV logs …")
    save_csv(genuine_records, impostor_records)
    save_train_test_csv(train_records, genuine_records)
    print()

    # ── Task 5: Visualisations ─────────────────────────────────────────────────
    print(SEP_MAJOR)
    print("  TASK 5 — VISUALISATIONS")
    print(SEP_MAJOR)
    print()
    if PLOT:
        plot_far_frr_curve(thresholds, far_vals, frr_vals, eer, eer_thresh)
        plot_score_distributions(genuine_scores, impostor_scores)
        plot_accuracy_chart(metrics, eer)
        plot_per_user_accuracy(genuine_records)
        plot_similarity_heatmap(probes, gallery)
        plot_train_vs_test_accuracy(
            train_metrics["accuracy"], metrics["accuracy"],
            metrics["far"], metrics["frr"],
        )
    else:
        print("  Skipped (matplotlib not installed).")
    print()

    # ── Task 6: Written analysis ───────────────────────────────────────────────
    print(SEP_MAJOR)
    print("  TASK 6 — THESIS-READY ANALYSIS")
    print(SEP_MAJOR)
    print()
    analysis_text = generate_analysis(
        metrics, genuine_records, impostor_records,
        eer, eer_thresh, genuine_scores, impostor_scores
    )
    print(analysis_text)

    analysis_path = os.path.join(RESULTS_DIR, "thesis_analysis.txt")
    with open(analysis_path, "w", encoding="utf-8") as f:
        f.write(analysis_text)
    print(f"  [File] {analysis_path}")

    # ── JSON summary (original) ────────────────────────────────────────────────
    summary = {
        "timestamp":       datetime.now().isoformat(),
        "threshold":       THRESHOLD,
        "margin":          MARGIN,
        "metrics":         metrics,
        "eer":             eer,
        "eer_threshold":   eer_thresh,
        "genuine_scores":  genuine_scores,
        "impostor_scores": impostor_scores,
    }
    json_path = os.path.join(RESULTS_DIR, "eval_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  [File] {json_path}")

    # ── JSON detailed summary (training vs. testing split) ─────────────────────
    save_detailed_summary_json(
        train_metrics, metrics,
        metrics["far"], metrics["frr"],
        eer, eer_thresh,
        n_users_eval,
    )

    print()
    print(SEP_MAJOR)
    print(f"  Evaluation complete.  Results in: {RESULTS_DIR}")
    print(SEP_MAJOR)
    print()


if __name__ == "__main__":
    main()
