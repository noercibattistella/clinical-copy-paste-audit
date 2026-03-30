import pandas as pd


def safe_str(value) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def classify_final_priority(note_score: float, doctor_score: float, same_doctor_as_previous: bool) -> str:
    """
    Prioridade consolidada de auditoria.
    """
    if note_score >= 90:
        return "critica"

    if note_score >= 80 and doctor_score >= 70:
        return "critica"

    if note_score >= 75:
        return "alta"

    if note_score >= 65 and doctor_score >= 60:
        return "alta"

    if note_score >= 55:
        return "media"

    if doctor_score >= 70 and same_doctor_as_previous:
        return "media"

    return "baixa"


def priority_rank(priority: str) -> int:
    mapping = {
        "critica": 4,
        "alta": 3,
        "media": 2,
        "baixa": 1
    }
    return mapping.get(priority, 0)


def classify_doctor_audit_band(score: float) -> str:
    if pd.isna(score):
        return "desconhecido"
    if score >= 85:
        return "critico"
    if score >= 70:
        return "alto"
    if score >= 50:
        return "moderado"
    return "baixo"


def main() -> None:
    notes_df = pd.read_csv("resultado_enriquecido.csv")
    doctors_df = pd.read_csv("doctor_pattern_result.csv")

    required_note_cols = {
        "doctor_id",
        "patient_id",
        "risk_score",
        "risk_label",
        "audit_priority",
        "same_doctor_as_previous"
    }

    required_doctor_cols = {
        "doctor_id",
        "doctor_repetition_score",
        "pattern_label",
        "num_notes",
        "num_pairs"
    }

    missing_notes = required_note_cols - set(notes_df.columns)
    missing_doctors = required_doctor_cols - set(doctors_df.columns)

    if missing_notes:
        raise ValueError(f"Colunas obrigatórias ausentes em resultado_enriquecido.csv: {missing_notes}")

    if missing_doctors:
        raise ValueError(f"Colunas obrigatórias ausentes em doctor_pattern_result.csv: {missing_doctors}")

    notes_df = notes_df.copy()
    doctors_df = doctors_df.copy()

    notes_df["doctor_id"] = notes_df["doctor_id"].astype(str)
    notes_df["patient_id"] = notes_df["patient_id"].astype(str)

    doctors_df["doctor_id"] = doctors_df["doctor_id"].astype(str)

    merged = notes_df.merge(
        doctors_df,
        on="doctor_id",
        how="left",
        suffixes=("", "_doctor")
    )

    merged["doctor_repetition_score"] = pd.to_numeric(
        merged["doctor_repetition_score"],
        errors="coerce"
    ).fillna(0)

    merged["risk_score"] = pd.to_numeric(
        merged["risk_score"],
        errors="coerce"
    ).fillna(0)

    merged["same_doctor_as_previous"] = merged["same_doctor_as_previous"].fillna(False).astype(bool)

    merged["final_audit_priority"] = merged.apply(
        lambda row: classify_final_priority(
            note_score=row["risk_score"],
            doctor_score=row["doctor_repetition_score"],
            same_doctor_as_previous=row["same_doctor_as_previous"]
        ),
        axis=1
    )

    merged["final_priority_rank"] = merged["final_audit_priority"].apply(priority_rank)
    merged["doctor_audit_band"] = merged["doctor_repetition_score"].apply(classify_doctor_audit_band)

    merged["combined_audit_score"] = (
        merged["risk_score"] * 0.70 +
        merged["doctor_repetition_score"] * 0.30
    ).round(2)

    merged["review_recommended"] = merged["final_priority_rank"] >= 3

    merged["doctor_pattern_relevant"] = merged["doctor_repetition_score"] >= 50
    merged["note_high_risk"] = merged["risk_score"] >= 75
    merged["note_very_high_risk"] = merged["risk_score"] >= 90

    merged["audit_signal_summary"] = (
        "nota=" + merged["risk_label"].astype(str) +
        " | medico=" + merged["pattern_label"].fillna("sem_dado").astype(str) +
        " | prioridade_final=" + merged["final_audit_priority"].astype(str)
    )

    final_columns_order = [
        "patient_id",
        "doctor_id",
        "current_created_at",
        "previous_created_at",
        "risk_score",
        "risk_label",
        "audit_priority",
        "doctor_repetition_score",
        "pattern_label",
        "doctor_audit_band",
        "combined_audit_score",
        "final_audit_priority",
        "final_priority_rank",
        "review_recommended",
        "doctor_pattern_relevant",
        "note_high_risk",
        "note_very_high_risk",
        "same_doctor_as_previous",
        "suspicious_sections",
        "overlap_snippets",
        "num_overlap_snippets",
        "num_suspicious_sections",
        "tfidf_cosine",
        "levenshtein_similarity",
        "jaccard_3gram",
        "behavior_score",
        "weighted_section_score",
        "subjetivo_score",
        "objetivo_score",
        "avaliacao_score",
        "conduta_score",
        "num_notes",
        "num_pairs",
        "high_similarity_pair_ratio",
        "very_high_similarity_pair_ratio",
        "mean_weighted_section_score",
        "audit_signal_summary",
        "current_note_preview",
        "previous_note_preview",
        "current_note_full",
        "previous_note_full"
    ]

    existing_final_columns = [col for col in final_columns_order if col in merged.columns]
    merged = merged[existing_final_columns].copy()

    audit_base_final = merged.sort_values(
        by=["final_priority_rank", "combined_audit_score", "risk_score"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    audit_top_notes = audit_base_final.sort_values(
        by=["final_priority_rank", "combined_audit_score", "risk_score"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    doctor_summary = (
        audit_base_final.groupby("doctor_id", dropna=False)
        .agg(
            num_flagged_notes=("doctor_id", "size"),
            max_note_score=("risk_score", "max"),
            mean_note_score=("risk_score", "mean"),
            doctor_repetition_score=("doctor_repetition_score", "max"),
            num_critical_notes=("final_audit_priority", lambda x: (x == "critica").sum()),
            num_high_notes=("final_audit_priority", lambda x: (x == "alta").sum()),
            num_review_recommended=("review_recommended", "sum"),
            num_patients=("patient_id", pd.Series.nunique)
        )
        .reset_index()
    )

    doctor_labels = doctors_df[
        ["doctor_id", "pattern_label", "num_notes", "num_pairs"]
    ].drop_duplicates(subset=["doctor_id"])

    audit_top_doctors = doctor_summary.merge(
        doctor_labels,
        on="doctor_id",
        how="left"
    )

    audit_top_doctors["mean_note_score"] = audit_top_doctors["mean_note_score"].round(2)

    audit_top_doctors["doctor_audit_band"] = audit_top_doctors["doctor_repetition_score"].apply(
        classify_doctor_audit_band
    )

    audit_top_doctors["doctor_priority_rank"] = (
        audit_top_doctors["doctor_repetition_score"] * 0.50 +
        audit_top_doctors["mean_note_score"] * 0.30 +
        audit_top_doctors["num_critical_notes"] * 10 +
        audit_top_doctors["num_high_notes"] * 5
    ).round(2)

    audit_top_doctors = audit_top_doctors.sort_values(
        by=[
            "doctor_priority_rank",
            "num_critical_notes",
            "doctor_repetition_score",
            "mean_note_score"
        ],
        ascending=[False, False, False, False]
    ).reset_index(drop=True)

    audit_base_final.to_csv("audit_base_final.csv", index=False)
    audit_top_notes.to_csv("audit_top_notes.csv", index=False)
    audit_top_doctors.to_csv("audit_top_doctors.csv", index=False)

    print("\n=== BASE FINAL DE AUDITORIA GERADA ===\n")
    print("Arquivos criados:")
    print("- audit_base_final.csv")
    print("- audit_top_notes.csv")
    print("- audit_top_doctors.csv")

    print("\n=== TOP 20 NOTAS PARA AUDITORIA ===\n")
    note_cols = [
        "patient_id",
        "doctor_id",
        "risk_score",
        "doctor_repetition_score",
        "combined_audit_score",
        "final_audit_priority",
        "risk_label",
        "pattern_label",
        "suspicious_sections"
    ]
    existing_note_cols = [col for col in note_cols if col in audit_top_notes.columns]
    print(audit_top_notes[existing_note_cols].head(20).to_string(index=False))

    print("\n=== TOP 20 MÉDICOS PARA AUDITORIA ===\n")
    doctor_cols = [
        "doctor_id",
        "doctor_priority_rank",
        "doctor_repetition_score",
        "mean_note_score",
        "num_flagged_notes",
        "num_critical_notes",
        "num_high_notes",
        "pattern_label",
        "doctor_audit_band"
    ]
    existing_doctor_cols = [col for col in doctor_cols if col in audit_top_doctors.columns]
    print(audit_top_doctors[existing_doctor_cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()