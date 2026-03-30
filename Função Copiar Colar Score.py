import re
import unicodedata
from dataclasses import dataclass
from typing import Optional, Dict, Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz.distance import Levenshtein


@dataclass
class NoteMetadata:
    note_id: str
    patient_id: str
    doctor_id: str
    created_at: str
    edit_time_seconds: Optional[float] = None
    num_edit_events: Optional[int] = None
    max_insert_burst: Optional[int] = None
    total_chars: Optional[int] = None


class ClinicalCopyPasteDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            lowercase=False
        )

    @staticmethod
    def normalize_text(text: str) -> str:
        if not text:
            return ""

        text = unicodedata.normalize("NFKC", text)
        text = text.lower()

        text = "".join(
            ch for ch in unicodedata.normalize("NFD", text)
            if unicodedata.category(ch) != "Mn"
        )

        text = re.sub(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", " <DATE> ", text)
        text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " <DATE> ", text)
        text = re.sub(r"\b\d{1,2}:\d{2}\b", " <TIME> ", text)
        text = re.sub(r"\b\d+(?:[.,]\d+)?\b", " <NUM> ", text)
        text = re.sub(r"\s+", " ", text).strip()

        return text

    @staticmethod
    def word_ngrams(text: str, n: int = 3) -> set[str]:
        tokens = text.split()
        if len(tokens) < n:
            return set()
        return {" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)}

    @staticmethod
    def jaccard(set_a: set[str], set_b: set[str]) -> float:
        if not set_a and not set_b:
            return 1.0
        union = set_a | set_b
        if not union:
            return 0.0
        return len(set_a & set_b) / len(union)

    @staticmethod
    def levenshtein_similarity(a: str, b: str) -> float:
        if not a and not b:
            return 1.0
        dist = Levenshtein.distance(a, b)
        return 1.0 - (dist / max(len(a), len(b), 1))

    def tfidf_cosine_similarity(self, a: str, b: str) -> float:
        X = self.vectorizer.fit_transform([a, b])
        return float(cosine_similarity(X[0], X[1])[0][0])

    @staticmethod
    def behavior_score(meta: NoteMetadata) -> float:
        total_chars = meta.total_chars or 0
        edit_time = meta.edit_time_seconds or 0.0
        max_burst = meta.max_insert_burst or 0
        num_events = meta.num_edit_events or 0

        chars_per_sec = (total_chars / edit_time) if edit_time > 0 else 0.0
        paste_like_burst_ratio = (max_burst / total_chars) if total_chars > 0 else 0.0

        score = 0.0

        if chars_per_sec > 15:
            score += 0.35
        elif chars_per_sec > 8:
            score += 0.20

        if paste_like_burst_ratio > 0.75:
            score += 0.45
        elif paste_like_burst_ratio > 0.50:
            score += 0.30

        if num_events <= 3:
            score += 0.20
        elif num_events <= 6:
            score += 0.10

        return min(score, 1.0)

    def compare_notes(
        self,
        current_text: str,
        previous_text: str,
        current_meta: NoteMetadata
    ) -> Dict[str, Any]:
        a = self.normalize_text(current_text)
        b = self.normalize_text(previous_text)

        tfidf_cos = self.tfidf_cosine_similarity(a, b)
        lev_sim = self.levenshtein_similarity(a, b)
        jaccard_3 = self.jaccard(self.word_ngrams(a, 3), self.word_ngrams(b, 3))
        behavior = self.behavior_score(current_meta)

        score = (
            tfidf_cos * 0.35 +
            lev_sim * 0.30 +
            jaccard_3 * 0.15 +
            behavior * 0.20
        )

        if score >= 0.90:
            risk_label = "quase_certo_copy_paste"
        elif score >= 0.75:
            risk_label = "alto_risco"
        elif score >= 0.55:
            risk_label = "risco_moderado"
        else:
            risk_label = "baixo_risco"

        return {
            "risk_score": round(score * 100, 2),
            "risk_label": risk_label,
            "features": {
                "tfidf_cosine": round(tfidf_cos, 4),
                "levenshtein_similarity": round(lev_sim, 4),
                "jaccard_3gram": round(jaccard_3, 4),
                "behavior_score": round(behavior, 4),
            }
        }


if __name__ == "__main__":
    detector = ClinicalCopyPasteDetector()

    current_note = """
    Paciente em regular estado geral, consciente, orientado, afebril,
    mantendo estabilidade hemodinâmica. Sem queixas no momento.
    """

    previous_note = """
    Paciente em regular estado geral, consciente, orientado, afebril,
    mantendo estabilidade hemodinâmica. Sem queixas no momento.
    """

    meta = NoteMetadata(
        note_id="n2",
        patient_id="p1",
        doctor_id="d1",
        created_at="2026-03-24T10:00:00",
        edit_time_seconds=12,
        num_edit_events=2,
        max_insert_burst=120,
        total_chars=len(current_note)
    )

    result = detector.compare_notes(current_note, previous_note, meta)
    print(result)