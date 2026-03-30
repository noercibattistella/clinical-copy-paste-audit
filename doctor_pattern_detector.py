from __future__ import annotations

import itertools
from typing import List, Dict, Any

import pandas as pd

from detector import ClinicalCopyPasteDetector


MIN_NOTES_PER_DOCTOR = 5
HIGH_SIMILARITY_THRESHOLD = 0.85
VERY_HIGH_SIMILARITY_THRESHOLD = 0.95


def safe_str(value) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def preview_text(text: str, max_len: int = 220) -> str:
    text = safe_str(text).replace("\n", " ").replace("\r", " ")
    text = " ".join(text.split())
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def list_to_pipe_text(items) -> str:
    if not items:
        return ""
    return " | ".join(str(x) for x in items)


def suspicious_sections_to_text(items) -> str:
    if not items:
        return ""
    formatted = []
    for item in items:
        section = item.get("section", "")
        score = item.get("score", "")
        formatted.append(f"{section}:{score}")
    return " | ".join(formatted)


def build_doctor_pairwise_metrics(
    doctor_df: pd.DataFrame,
    detector: ClinicalCopyPasteDetector
) -> Dict[str, Any]:
    doctor_df = doctor_df.copy().reset_index(drop=True)

    texts: List[str] = doctor_df["note_text"].fillna("").astype(str).tolist()
    note_ids: List[str] = doctor_df.index.astype(str).tolist()

    if len(texts) < 2:
        return {
            "num_notes": len(texts),
            "num_pairs": 0,
            "mean_tfidf": None,
            "max_tfidf": None,
            "mean_levenshtein": None,
            "max_levenshtein": None,
            "mean_jaccard_3gram": None,
            "max_jaccard_3gram": None,
            "mean_weighted_section_score": None,
            "max_weighted_section_score": None,
            "high_similarity_pair_ratio": None,
            "very_high_similarity_pair_ratio": None,
            "doctor_repetition_score": None,
            "top_suspicious_pairs": []
        }

    tfidf_scores = []
    lev_scores = []
    jaccard_scores = []
    section_scores = []
    suspicious_pairs = []

    pairs = list(itertools.combinations(range(len(texts)), 2))

    for i, j in pairs:
        text_a = texts[i]
        text_b = texts[j]

        normalized_a = detector.normalize_text(text_a)
        normalized_b = detector.normalize_text(text_b)

        tfidf = detector.tfidf_cosine_similarity(normalized_a, normalized_b)
        lev = detector.levenshtein_similarity(normalized_a, normalized_b)
        jaccard = detector.jaccard(
            detector.word_ngrams(normalized_a, 3),
            detector.word_ngrams(normalized_b, 3)
        )

        section_result = detector.compare_sections(text_a, text_b)
        section_risk = detector.summarize_section_risk(section_result["section_similarity"])
        weighted_section_score = section_risk["weighted_section_score"]

        pair_score = (
            tfidf * 0.35 +
            lev * 0.25 +
            jaccard * 0.10 +
            weighted_section_score * 0.30
        )

        overlaps = detector.highlight_overlap(
            normalized_a,
            normalized_b,
            min_size=20,
            max_snippets=3
        )

        tfidf_scores.append(tfidf)
        lev_scores.append(lev)
        jaccard_scores.append(jaccard)
        section_scores.append(weighted_section_score)

        suspicious_pairs.append({
            "note_idx_a": note_ids[i],
            "note_idx_b": note_ids[j],
            "tfidf_cosine": round(tfidf, 4),
            "levenshtein_similarity": round(lev, 4),
            "jaccard_3gram": round(jaccard, 4),
            "weighted_section_score": round(weighted_section_score, 4),
            "pair_score": round(pair_score, 4),
            "suspicious_sections": suspicious_sections_to_text(
                section_risk.get("suspicious_sections", [])
            ),
            "overlap_snippets": list_to_pipe_text(overlaps),
            "note_a_preview": preview_text(text_a, 220),
            "note_b_preview": preview_text(text_b, 220)
        })

    suspicious_pairs = sorted(
        suspicious_pairs,
        key=lambda x: x["pair_score"],
        reverse=True
    )

    high_pairs = [
        x for x in suspicious_pairs
        if x["pair_score"] >= HIGH_SIMILARITY_THRESHOLD
    ]
    very_high_pairs = [
        x for x in suspicious_pairs
        if x["pair_score"] >= VERY_HIGH_SIMILARITY_THRESHOLD
    ]

    mean_pair_score = sum(x["pair_score"] for x in suspicious_pairs) / len(suspicious_pairs)
    high_ratio = len(high_pairs) / len(suspicious_pairs)
    very_high_ratio = len(very_high_pairs) / len(suspicious_pairs)

    doctor_repetition_score = (
        mean_pair_score * 0.45 +
        high_ratio * 0.30 +
        very_high_ratio * 0.15 +
        (sum(section_scores) / len(section_scores)) * 0.10
    ) * 100

    return {
        "num_notes": len(texts),
        "num_pairs": len(suspicious_pairs),
        "mean_tfidf": round(sum(tfidf_scores) / len(tfidf_scores), 4),
        "max_tfidf": round(max(tfidf_scores), 4),
        "mean_levenshtein": round(sum(lev_scores) / len(lev_scores), 4),
        "max_levenshtein": round(max(lev_scores), 4),
        "mean_jaccard_3gram": round(sum(jaccard_scores) / len(jaccard_scores), 4),
        "max_jaccard_3gram": round(max(jaccard_scores), 4),
        "mean_weighted_section_score": round(sum(section_scores) / len(section_scores), 4),
        "max_weighted_section_score": round(max(section_scores), 4),
        "high_similarity_pair_ratio": round(high_ratio, 4),
        "very_high_similarity_pair_ratio": round(very_high_ratio, 4),
        "doctor_repetition_score": round(doctor_repetition_score, 2),
        "top_suspicious_pairs": suspicious_pairs[:5]
    }


def classify_doctor_pattern(score: float | None, num_notes: int) -> str:
    if score is None or num_notes < MIN_NOTES_PER_DOCTOR:
        return "amostra_insuficiente"
    if score >= 85:
        return "padrao_altamente_repetitivo"
    if score >= 70:
        return "padrao_repetitivo_alto"
    if score >= 50:
        return "padrao_repetitivo_moderado"
    return "padrao_baixo"


def main() -> None:
    df = pd.read_csv("dados.csv")

    required_cols = {"doctor_id", "note_text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes no CSV: {missing}")

    df = df.dropna(subset=["doctor_id", "note_text"]).copy()
    df["doctor_id"] = df["doctor_id"].astype(str)
    df["note_text"] = df["note_text"].astype(str)

    detector = ClinicalCopyPasteDetector()
    doctor_results = []

    for doctor_id, doctor_df in df.groupby("doctor_id"):
        metrics = build_doctor_pairwise_metrics(doctor_df, detector)
        label = classify_doctor_pattern(
            metrics["doctor_repetition_score"],
            metrics["num_notes"]
        )

        top_pairs = metrics.get("top_suspicious_pairs", [])

        doctor_results.append({
            "doctor_id": doctor_id,
            "num_notes": metrics["num_notes"],
            "num_pairs": metrics["num_pairs"],
            "mean_tfidf": metrics["mean_tfidf"],
            "max_tfidf": metrics["max_tfidf"],
            "mean_levenshtein": metrics["mean_levenshtein"],
            "max_levenshtein": metrics["max_levenshtein"],
            "mean_jaccard_3gram": metrics["mean_jaccard_3gram"],
            "max_jaccard_3gram": metrics["max_jaccard_3gram"],
            "mean_weighted_section_score": metrics["mean_weighted_section_score"],
            "max_weighted_section_score": metrics["max_weighted_section_score"],
            "high_similarity_pair_ratio": metrics["high_similarity_pair_ratio"],
            "very_high_similarity_pair_ratio": metrics["very_high_similarity_pair_ratio"],
            "doctor_repetition_score": metrics["doctor_repetition_score"],
            "pattern_label": label,
            "top_pair_1": str(top_pairs[0]) if len(top_pairs) > 0 else "",
            "top_pair_2": str(top_pairs[1]) if len(top_pairs) > 1 else "",
            "top_pair_3": str(top_pairs[2]) if len(top_pairs) > 2 else "",
            "top_pair_4": str(top_pairs[3]) if len(top_pairs) > 3 else "",
            "top_pair_5": str(top_pairs[4]) if len(top_pairs) > 4 else "",
        })

    result_df = pd.DataFrame(doctor_results)

    if result_df.empty:
        print("Nenhum resultado encontrado.")
        result_df.to_csv("doctor_pattern_result.csv", index=False)
        return

    result_df = result_df.sort_values(
        by=["doctor_repetition_score", "num_notes"],
        ascending=[False, False]
    ).reset_index(drop=True)

    result_df.to_csv("doctor_pattern_result.csv", index=False)

    print("\n=== RANKING DE REPETIÇÃO POR MÉDICO ===\n")
    print(
        result_df[
            [
                "doctor_id",
                "num_notes",
                "num_pairs",
                "doctor_repetition_score",
                "pattern_label",
                "high_similarity_pair_ratio",
                "very_high_similarity_pair_ratio",
                "mean_weighted_section_score"
            ]
        ].to_string(index=False)
    )

    print("\nArquivo gerado: doctor_pattern_result.csv")


if __name__ == "__main__":
    main()