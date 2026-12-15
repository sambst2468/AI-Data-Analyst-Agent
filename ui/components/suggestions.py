from app.schemas.dataset import ColumnProfile, DatasetProfile


def _is_non_id_categorical(col: ColumnProfile) -> bool:
    lowered = col.name.lower()
    if lowered == "id" or lowered.endswith("_id"):
        return False
    return col.inferred_type in {"text", "boolean"} and 2 <= col.unique_count <= 25


def _is_non_id_numeric(col: ColumnProfile) -> bool:
    lowered = col.name.lower()
    if lowered == "id" or lowered.endswith("_id"):
        return False
    return col.inferred_type in {"integer", "float"}


def build_suggested_questions(profile: DatasetProfile | None) -> list[str]:
    """Generate schema-driven suggested questions deterministically without an LLM."""
    if profile is None or not profile.columns:
        return []

    categories = [col for col in profile.columns if _is_non_id_categorical(col)]
    numerics = [col for col in profile.columns if _is_non_id_numeric(col)]
    dates = [col for col in profile.columns if col.inferred_type == "datetime"]

    suggestions: list[str] = []
    if categories and numerics:
        suggestions.append(f"What is the average {numerics[0].name} by {categories[0].name}?")
    if len(categories) >= 2:
        suggestions.append(f"Which {categories[0].name} has the highest {categories[1].name} rate?")
    elif categories:
        suggestions.append(f"How many rows are in each {categories[0].name}?")
    if dates and numerics:
        suggestions.append(f"Is {numerics[0].name} trending over {dates[0].name}?")
    if numerics:
        suggestions.append(f"Are there any unusual values in {numerics[0].name}?")
    suggestions.append("Summarize this dataset.")

    deduped = list(dict.fromkeys(suggestions))
    return deduped[:4]
