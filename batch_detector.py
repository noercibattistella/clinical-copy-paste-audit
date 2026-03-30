import pandas as pd

from detector import ClinicalCopyPasteDetector, NoteMetadata


def safe_str(value) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def preview_text(text: str, max_len: int = 300) -> str:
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


def main() -> None:
    df = pd.read_csv("dados.csv")

    required_cols = {"patient_id", "doctor_id", "note_text", "created_at"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes no CSV: {missing}")

    df = df.copy()
    df["patient_id"] = df["patient_id"].astype(str)
    df["doctor_id"] = df["doctor_id"].astype(str)
    df["note_text"] = df["note_text"].fillna("").astype(str)
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")

    df = df.sort_values(by=["patient_id", "created_at"]).reset_index(drop=True)

    detector = ClinicalCopyPasteDetector()
    results = []

    for i in range(1, len(df)):
        current = df.iloc[i]
        previous = df.iloc[i - 1]

        if current["patient_id"] != previous["patient_id"]:
            continue

        current_note_text = safe_str(current["note_text"])
        previous_note_text = safe_str(previous["note_text"])

        meta = NoteMetadata(
            note_id=safe_str(i),
            patient_id=safe_str(current["patient_id"]),
            doctor_id=safe_str(current["doctor_id"]),
            created_at=safe_str(current["created_at"]),
            edit_time_seconds=float(current["edit_time_seconds"]) if "edit_time_seconds" in df.columns and pd.notna(current["edit_time_seconds"]) else 0.0,
            num_edit_events=int(current["num_edit_events"]) if "num_edit_events" in df.columns and pd.notna(current["num_edit_events"]) else 0,
            max_insert_burst=int(current["max_insert_burst"]) if "max_insert_burst" in df.columns and pd.notna(current["max_insert_burst"]) else 0,
            total_chars=len(current_note_text)
        )

        result = detector.compare_notes(
            current_text=current_note_text,
            previous_text=previous_note_text,
            current_meta=meta
        )

        features = result.get("features", {})
        section_similarity = result.get("section_similarity", {})

        conduta_score = section_similarity.get("conduta", {}).get("score")
        avaliacao_score = section_similarity.get("avaliacao", {}).get("score")
        objetivo_score = section_similarity.get("objetivo", {}).get("score")
        subjetivo_score = section_similarity.get("subjetivo", {}).get("score")

        risk_score = result["risk_score"]

        if risk_score >= 85:
            audit_priority = "alta"
        elif risk_score >= 60:
            audit_priority = "media"
        else:
            audit_priority = "baixa"

        results.append({
            "current_row_idx": i,
            "previous_row_idx": i - 1,
            "patient_id": safe_str(current["patient_id"]),
            "doctor_id": safe_str(current["doctor_id"]),
            "current_created_at": safe_str(current["created_at"]),
            "previous_created_at": safe_str(previous["created_at"]),
            "risk_score": risk_score,
            "risk_label": result["risk_label"],
            "audit_priority": audit_priority,
            "is_high_risk": risk_score >= 75,
            "is_very_high": risk_score >= 90,
            "same_doctor_as_previous": safe_str(current["doctor_id"]) == safe_str(previous["doctor_id"]),
            "overlap_snippets": list_to_pipe_text(result.get("overlap_snippets", [])),
            "suspicious_sections": suspicious_sections_to_text(result.get("suspicious_sections", [])),
            "num_overlap_snippets": len(result.get("overlap_snippets", [])),
            "num_suspicious_sections": len(result.get("suspicious_sections", [])),
            "tfidf_cosine": features.get("tfidf_cosine"),
            "levenshtein_similarity": features.get("levenshtein_similarity"),
            "jaccard_3gram": features.get("jaccard_3gram"),
            "behavior_score": features.get("behavior_score"),
            "weighted_section_score": features.get("weighted_section_score"),
            "subjetivo_score": subjetivo_score,
            "objetivo_score": objetivo_score,
            "avaliacao_score": avaliacao_score,
            "conduta_score": conduta_score,
            "current_note_preview": preview_text(current_note_text, max_len=300),
            "previous_note_preview": preview_text(previous_note_text, max_len=300),
            "current_note_full": current_note_text,
            "previous_note_full": previous_note_text
        })

    out = pd.DataFrame(results)

    if out.empty:
        print("Nenhuma comparação válida encontrada.")
        out.to_csv("resultado_enriquecido.csv", index=False)
        return

    out = out.sort_values(
        by=["risk_score", "audit_priority", "current_created_at"],
        ascending=[False, True, True]
    ).reset_index(drop=True)

    out.to_csv("resultado_enriquecido.csv", index=False)

    print("\n=== TOP COMPARAÇÕES SUSPEITAS ===\n")
    print(
        out[
            [
                "patient_id",
                "doctor_id",
                "current_created_at",
                "risk_score",
                "risk_label",
                "audit_priority",
                "same_doctor_as_previous",
                "suspicious_sections"
            ]
        ].head(20).to_string(index=False)
    )

    print("\nArquivo gerado: resultado_enriquecido.csv")


if __name__ == "__main__":
    main()