from collections import Counter, deque
from dataclasses import dataclass
from statistics import mean
from typing import Optional


@dataclass
class FrameObservation:
    status: str
    identity: Optional[str]
    email: Optional[str]
    confidence: float
    margin: float


class TemporalVerificationBuffer:
    """Accumulates frame-level predictions and emits stable verification outcomes."""

    def __init__(self, window_size=5, required_votes=4):
        self.window_size = max(3, int(window_size))
        self.required_votes = max(2, min(int(required_votes), self.window_size))
        self.frames = deque(maxlen=self.window_size)
        self.last_emitted_signature = None

    def reset(self):
        self.frames.clear()
        self.last_emitted_signature = None

    def add(self, observation: FrameObservation):
        self.frames.append(observation)

    def summarize(self):
        frame_count = len(self.frames)
        if frame_count == 0:
            return {
                "stable": False,
                "status": "Pending",
                "identity": None,
                "email": None,
                "confidence": 0.0,
                "margin": 0.0,
                "votes": 0,
                "window_size": self.window_size,
                "required_votes": self.required_votes,
            }

        verified_frames = [
            frame
            for frame in self.frames
            if frame.status == "Verified" and frame.email
        ]
        if verified_frames:
            vote_counts = Counter(frame.email for frame in verified_frames)
            winner_email, winner_votes = vote_counts.most_common(1)[0]
            if winner_votes >= self.required_votes:
                winner_frames = [frame for frame in verified_frames if frame.email == winner_email]
                latest = winner_frames[-1]
                return {
                    "stable": True,
                    "status": "Verified",
                    "identity": latest.identity,
                    "email": latest.email,
                    "confidence": float(mean(frame.confidence for frame in winner_frames)),
                    "margin": float(mean(frame.margin for frame in winner_frames)),
                    "votes": winner_votes,
                    "window_size": self.window_size,
                    "required_votes": self.required_votes,
                }

        if frame_count >= self.window_size:
            ambiguous_frames = [frame for frame in self.frames if frame.status == "Ambiguous"]
            if len(ambiguous_frames) >= self.required_votes:
                latest = ambiguous_frames[-1]
                return {
                    "stable": True,
                    "status": "Ambiguous",
                    "identity": latest.identity,
                    "email": latest.email,
                    "confidence": float(mean(frame.confidence for frame in ambiguous_frames)),
                    "margin": float(mean(frame.margin for frame in ambiguous_frames)),
                    "votes": len(ambiguous_frames),
                    "window_size": self.window_size,
                    "required_votes": self.required_votes,
                }

            unknown_frames = [frame for frame in self.frames if frame.status == "Unknown"]
            if len(unknown_frames) >= self.required_votes:
                latest = unknown_frames[-1]
                return {
                    "stable": True,
                    "status": "Unknown",
                    "identity": None,
                    "email": None,
                    "confidence": float(mean(frame.confidence for frame in unknown_frames)),
                    "margin": float(mean(frame.margin for frame in unknown_frames)),
                    "votes": len(unknown_frames),
                    "window_size": self.window_size,
                    "required_votes": self.required_votes,
                }

        latest = self.frames[-1]
        verified_vote_count = Counter(
            frame.email for frame in verified_frames if frame.email
        )
        leading_votes = verified_vote_count.most_common(1)[0][1] if verified_vote_count else 0
        return {
            "stable": False,
            "status": "Pending",
            "identity": latest.identity if latest.status == "Verified" else None,
            "email": latest.email if latest.status == "Verified" else None,
            "confidence": float(latest.confidence),
            "margin": float(latest.margin),
            "votes": leading_votes,
            "window_size": self.window_size,
            "required_votes": self.required_votes,
        }

    def should_emit(self, summary):
        if not summary.get('stable'):
            return False

        signature = (summary.get('status'), summary.get('email'))
        if signature == self.last_emitted_signature:
            return False

        self.last_emitted_signature = signature
        return True
