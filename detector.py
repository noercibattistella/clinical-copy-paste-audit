import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional, Dict, Any, List, Set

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

        text = str(text)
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
    def word_ngrams(text: str, n: int = 3) -> Set[str]:
        tokens = text.split()
        if len(tokens) < n:
            return set()
        return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}

    @staticmethod
    def jaccard(set_a: Set[str], set_b: Set[str]) -> float:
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
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0

        try:
            X = self.vectorizer.fit_transform([a, b])
            return float(cosine_similarity(X[0], X[1])[0][0])
        except ValueError:
            return 0.0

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

    @staticmethod
    def split_sections(text: str) -> Dict[str, str]:
        """
        Separação heurística simples de seções clínicas.
        Não depende de padrão perfeito.
        """
        if not text:
            return {
                "subjetivo": "",
                "objetivo": "",
                "avaliacao": "",
                "conduta": "",
                "texto_livre": ""
            }

        original_text = str(text)
        lowered = original_text.lower()

        patterns = {
            "subjetivo": [
                r"\bsubjetivo\b",
                r"\bhistoria\b",
                r"\bqueixa\b",
                r"\bhda\b"
            ],
            "objetivo": [
                r"\bobjetivo\b",
                r"\bexame fisico\b",
                r"\bexame físico\b",
                r"\bex físico\b",
                r"\bexame\b"
            ],
            "avaliacao": [
                r"\bavaliacao\b",
                r"\bavaliação\b",
                r"\bimpressao\b",
                r"\bimpressão\b",
                r"\bdiagnostico\b",
                r"\bdiagnóstico\b"
            ],
            "conduta": [
                r"\bconduta\b",
                r"\bplano\b",
                r"\bprescricao\b",
                r"\bprescrição\b"
            ]
        }

        matches = []

        for section_name, section_patterns in patterns.items():
            for pattern in section_patterns:
                match = re.search(pattern, lowered)
                if match:
                    matches.append((match.start(), match.end(), section_name))
                    break

        matches = sorted(matches, key=lambda x: x[0])

        sections = {
            "subjetivo": "",
            "objetivo": "",
            "avaliacao": "",
            "conduta": "",
            "texto_livre": original_text.strip()
        }

        if not matches:
            return sections

        for idx, (start, end, section_name) in enumerate(matches):
            next_start = matches[idx + 1][0] if idx + 1 < len(matches) else len(original_text)
            content = original_text[end:next_start].strip(" :\n\t-")
            sections[section_name] = content

        return sections

    @staticmethod
    def highlight_overlap(a: str, b: str, min_size: int = 20, max_snippets: int = 5) -> List[str]:
        """
        Destaca blocos textuais repetidos entre dois textos.
        """
        if not a or not b:
            return []

        matcher = SequenceMatcher(None, a, b)
        snippets = []
        seen = set()

        for match in matcher.get_matching_blocks():
            snippet = a[match.a: match.a + match.size].strip()

            if len(snippet) < min_size:
                continue

            snippet = re.sub(r"\s+", " ", snippet).strip()

            if not snippet:
                continue

            if snippet in seen:
                continue

            seen.add(snippet)
            snippets.append(snippet)

            if len(snippets) >= max_snippets:
                break

        return snippets

    def compute_text_similarity_bundle(self, text_a: str, text_b: str) -> Dict[str, float]:
        a = self.normalize_text(text_a)
        b = self.normalize_text(text_b)

        tfidf_cos = self.tfidf_cosine_similarity(a, b)
        lev_sim = self.levenshtein_similarity(a, b)
        jaccard_3 = self.jaccard(self.word_ngrams(a, 3), self.word_ngrams(b, 3))

        return {
            "tfidf_cosine": tfidf_cos,
            "levenshtein_similarity": lev_sim,
            "jaccard_3gram": jaccard_3
        }

    def compare_sections(self, current_text: str, previous_text: str) -> Dict[str, Any]:
        current_sections = self.split_sections(current_text)
        previous_sections = self.split_sections(previous_text)

        compared_sections = {}

        for section_name in ["subjetivo", "objetivo", "avaliacao", "conduta"]:
            cur = current_sections.get(section_name, "")
            prev = previous_sections.get(section_name, "")

            if cur.strip() or prev.strip():
                metrics = self.compute_text_similarity_bundle(cur, prev)
                section_score = (
                    metrics["tfidf_cosine"] * 0.50 +
                    metrics["levenshtein_similarity"] * 0.30 +
                    metrics["jaccard_3gram"] * 0.20
                )

                compared_sections[section_name] = {
                    "present_in_current": bool(cur.strip()),
                    "present_in_previous": bool(prev.strip()),
                    "score": round(section_score, 4),
                    "tfidf_cosine": round(metrics["tfidf_cosine"], 4),
                    "levenshtein_similarity": round(metrics["levenshtein_similarity"], 4),
                    "jaccard_3gram": round(metrics["jaccard_3gram"], 4),
                    "overlap_snippets": self.highlight_overlap(
                        self.normalize_text(cur),
                        self.normalize_text(prev),
                        min_size=15,
                        max_snippets=3
                    )
                }

        return {
            "current_sections": current_sections,
            "previous_sections": previous_sections,
            "section_similarity": compared_sections
        }

    @staticmethod
    def summarize_section_risk(section_similarity: Dict[str, Any]) -> Dict[str, Any]:
        priority_weights = {
            "subjetivo": 0.15,
            "objetivo": 0.20,
            "avaliacao": 0.30,
            "conduta": 0.35
        }

        weighted_score = 0.0
        total_weight = 0.0
        suspicious_sections = []

        for section_name, data in section_similarity.items():
            score = data.get("score", 0.0)
            weight = priority_weights.get(section_name, 0.0)

            weighted_score += score * weight
            total_weight += weight

            if score >= 0.85:
                suspicious_sections.append({
                    "section": section_name,
                    "score": round(score * 100, 2)
                })

        normalized_score = (weighted_score / total_weight) if total_weight > 0 else 0.0

        return {
            "weighted_section_score": round(normalized_score, 4),
            "suspicious_sections": suspicious_sections
        }

    def compare_notes(
        self,
        current_text: str,
        previous_text: str,
        current_meta: NoteMetadata
    ) -> Dict[str, Any]:
        current_norm = self.normalize_text(current_text)
        previous_norm = self.normalize_text(previous_text)

        base_metrics = self.compute_text_similarity_bundle(current_text, previous_text)
        tfidf_cos = base_metrics["tfidf_cosine"]
        lev_sim = base_metrics["levenshtein_similarity"]
        jaccard_3 = base_metrics["jaccard_3gram"]

        behavior = self.behavior_score(current_meta)

        section_data = self.compare_sections(current_text, previous_text)
        section_risk = self.summarize_section_risk(section_data["section_similarity"])
        weighted_section_score = section_risk["weighted_section_score"]

        overlaps = self.highlight_overlap(
            current_norm,
            previous_norm,
            min_size=20,
            max_snippets=5
        )

        score = (
            tfidf_cos * 0.25 +
            lev_sim * 0.20 +
            jaccard_3 * 0.10 +
            behavior * 0.20 +
            weighted_section_score * 0.25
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
            "overlap_snippets": overlaps,
            "suspicious_sections": section_risk["suspicious_sections"],
            "features": {
                "tfidf_cosine": round(tfidf_cos, 4),
                "levenshtein_similarity": round(lev_sim, 4),
                "jaccard_3gram": round(jaccard_3, 4),
                "behavior_score": round(behavior, 4),
                "weighted_section_score": round(weighted_section_score, 4),
            },
            "section_similarity": section_data["section_similarity"]
        }


if __name__ == "__main__":
    detector = ClinicalCopyPasteDetector()

    current_note = """
    Subjetivo: Paciente sem queixas no momento.
    Exame físico: consciente, orientado, afebril, hemodinamicamente estável.
    Avaliação: quadro clínico estável, sem intercorrências.
    Conduta: manter observação clínica e medicações habituais.
    """

    previous_note = """
    Subjetivo: Paciente sem queixas no momento.
    Exame físico: consciente, orientado, afebril, hemodinamicamente estável.
    Avaliação: quadro clínico estável, sem intercorrências.
    Conduta: manter observação clínica e medicações habituais.
    """

    meta = NoteMetadata(
        note_id="n2",
        patient_id="p1",
        doctor_id="d1",
        created_at="2026-03-25T10:00:00",
        edit_time_seconds=12,
        num_edit_events=2,
        max_insert_burst=180,
        total_chars=len(current_note)
    )

    result = detector.compare_notes(current_note, previous_note, meta)

    print("\n=== RESULTADO GERAL ===")
    print(f"risk_score: {result['risk_score']}")
    print(f"risk_label: {result['risk_label']}")

    print("\n=== FEATURES ===")
    for k, v in result["features"].items():
        print(f"{k}: {v}")

    print("\n=== TRECHOS REPETIDOS ===")
    for snippet in result["overlap_snippets"]:
        print(f"- {snippet}")

    print("\n=== SEÇÕES SUSPEITAS ===")
    for section in result["suspicious_sections"]:
        print(f"- {section['section']}: {section['score']}")

    print("\n=== DETALHE POR SEÇÃO ===")
    for section_name, metrics in result["section_similarity"].items():
        print(f"\n[{section_name}]")
        for k, v in metrics.items():
            print(f"{k}: {v}")