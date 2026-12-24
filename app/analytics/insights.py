import json
import re
from typing import Literal

from app.analytics.facts import format_fact_value
from app.errors import GatewayTimeoutError, UpstreamLLMError
from app.llm.base import InvalidLLMOutputError, LLMProvider, LLMUsage
from app.schemas.analytics import FactItem, InsightDraft, InsightList, RenderedInsight

_PLACEHOLDER_RE = re.compile(r"\{([^{}]+)\}")
_DIGIT_RE = re.compile(r"\d")
_TYPICAL_LEVELS_RE = re.compile(r"\btypical\s+levels?\b", re.IGNORECASE)

INSIGHTS_SYSTEM_PROMPT = (
    "You write clear business insights for a business manager using ONLY the provided fact IDs.\n"
    "Rules:\n"
    "- Return up to 5 items in an InsightList.\n"
    "- Write in plain everyday English for a business manager. Avoid statistical jargon "
    "(never mention Theil-Sen, Mann-Kendall, modified z-score, IQR, residuals, or p-values).\n"
    "- Explain trends in practical terms (for example: 'Across {f1} {f1_label}, typical growth "
    "is about {f2} per period.') and name any flagged period placeholder such as {f5} "
    "when present.\n"
    "- Never write a 'typical levels' observation or generalize typical levels from a single row "
    "or a top-N list of groups.\n"
    "- Only emit a comparison insight when an overall baseline rate fact is provided (comparing "
    "the group's rate against the overall rate).\n"
    "- Fact labels are lowercase phrases for mid-sentence use. Start sentences naturally with a "
    "capitalized word (for example 'Across', 'The', or 'An') rather than starting mid-phrase.\n"
    "- Each template may reference fact values with {f1} and labels with {f1_label}.\n"
    "- NEVER type any digit or number outside a {placeholder}.\n"
    "- Never claim causation or why something happened. Phrase suggestions as "
    "things to investigate.\n"
    "- List every referenced fact ID in fact_ids."
)


def verify_insight_template(
    draft: InsightDraft,
    facts_by_id: dict[str, FactItem],
) -> str | None:
    """Validate an insight template against strict placeholder and no-digit rules."""
    template = draft.template.strip()
    if not template:
        return "Insight template cannot be empty."

    stripped_braces = _PLACEHOLDER_RE.sub("", template)
    if "{" in stripped_braces or "}" in stripped_braces:
        return "Insight template contains malformed braces."

    if _DIGIT_RE.search(stripped_braces):
        return "Insight template must not contain digits outside placeholders."

    if _TYPICAL_LEVELS_RE.search(stripped_braces):
        return "Insight template must not emit a typical levels observation."

    placeholders = _PLACEHOLDER_RE.findall(template)
    if not placeholders:
        return "Insight template must reference at least one fact placeholder."

    referenced_ids: set[str] = set()
    for placeholder in placeholders:
        fact_id = placeholder[: -len("_label")] if placeholder.endswith("_label") else placeholder
        if fact_id not in facts_by_id:
            return f"Unknown placeholder '{{{placeholder}}}'."
        referenced_ids.add(fact_id)

    for declared_id in draft.fact_ids:
        if declared_id not in facts_by_id:
            return f"Unknown fact_id '{declared_id}'."

    return None


def render_insight(
    draft: InsightDraft,
    facts_by_id: dict[str, FactItem],
    *,
    source: Literal["model", "fallback"] = "model",
) -> RenderedInsight:
    """Render verified template placeholders using computed facts and small-sample labels."""
    rendered = draft.template.strip()
    referenced_ids: list[str] = []

    for placeholder in _PLACEHOLDER_RE.findall(rendered):
        if placeholder.endswith("_label"):
            fact_id = placeholder[: -len("_label")]
            fact = facts_by_id[fact_id]
            rendered = rendered.replace(f"{{{placeholder}}}", fact.label)
        else:
            fact_id = placeholder
            fact = facts_by_id[fact_id]
            rendered = rendered.replace(f"{{{placeholder}}}", format_fact_value(fact))
        if fact_id not in referenced_ids:
            referenced_ids.append(fact_id)

    for fid in draft.fact_ids:
        if fid in facts_by_id and fid not in referenced_ids:
            referenced_ids.append(fid)

    small_sample_notes: list[str] = []
    for fid in referenced_ids:
        n_val = facts_by_id[fid].n
        if n_val is not None and n_val < 30:
            small_sample_notes.append(f"n={n_val}")
    if small_sample_notes and "small sample" not in rendered.lower():
        rendered = f"{rendered} (small sample: {', '.join(small_sample_notes)})"

    return RenderedInsight(
        type=draft.type,
        text=rendered,
        fact_ids=referenced_ids,
        source=source,
    )


def _fallback_template_for_fact(fact: FactItem) -> str:
    label = fact.label.lower()
    fid = fact.id
    if label == "analyzed periods":
        return f"The analysis covers {{{fid}}} periods."
    if " change per " in label:
        return f"The {{{fid}_label}} averages about {{{fid}}}."
    if label == "trend significance p-value":
        return f"The chance this pattern occurred randomly is {{{fid}}}."
    if label == "unusual periods detected":
        noun = "period" if fact.value == 1 else "periods"
        return f"Detected {{{fid}}} unusual {noun}."
    if label == "unusual period":
        return f"An unusual value occurred in {{{fid}}}."
    if label == "unusual periods":
        return f"Unusual values occurred in {{{fid}}}."
    if label.startswith("unusual values in "):
        return f"Detected {{{fid}}} {{{fid}_label}}."
    if label.startswith("normal "):
        return f"The {{{fid}_label}} is {{{fid}}}."
    if label.startswith("flagged "):
        return f"Flagged entries include {{{fid}}}."
    if label == "row count":
        return f"The dataset contains {{{fid}}} rows."
    if label == "column count":
        return f"The dataset has {{{fid}}} columns."
    if label == "exact duplicate rows":
        return f"Found {{{fid}}} exact duplicate rows."
    if label.startswith("average "):
        return f"The {{{fid}_label}} is {{{fid}}}."
    if label == "returned rows":
        return f"The query returned {{{fid}}} rows."
    return f"{{{fid}_label}} is {{{fid}}}."


def build_deterministic_insights(facts: list[FactItem]) -> list[RenderedInsight]:
    """Build safe deterministic insight sentences from computed facts."""
    facts_by_id = {fact.id: fact for fact in facts}
    overall_fact = next(
        (fact for fact in facts if fact.label.lower().startswith("overall ")),
        None,
    )
    rendered: list[RenderedInsight] = []
    if overall_fact is not None and facts and facts[0].id != overall_fact.id:
        lead = facts[0]
        draft = InsightDraft(
            type="observation",
            template=(
                f"{{{lead.id}_label}} is {{{lead.id}}} compared to "
                f"{{{overall_fact.id}_label}} of {{{overall_fact.id}}}."
            ),
            fact_ids=[lead.id, overall_fact.id],
        )
        item = render_insight(draft, facts_by_id, source="fallback")
        if item.text:
            item = item.model_copy(update={"text": item.text[:1].upper() + item.text[1:]})
        rendered.append(item)
        remaining = [f for f in facts[1:] if f.id != overall_fact.id][:4]
    else:
        remaining = facts[:5]

    for fact in remaining:
        draft = InsightDraft(
            type="observation",
            template=_fallback_template_for_fact(fact),
            fact_ids=[fact.id],
        )
        item = render_insight(draft, facts_by_id, source="fallback")
        if item.text:
            item = item.model_copy(update={"text": item.text[:1].upper() + item.text[1:]})
        rendered.append(item)
    return rendered


def generate_grounded_insights(
    facts: list[FactItem],
    llm: LLMProvider,
    timeout_s: int,
    *,
    query_result_scope: Literal["general", "single_row", "top_n"] = "general",
) -> tuple[list[RenderedInsight], LLMUsage]:
    """Generate, verify, retry once, and render grounded insights with fallback."""
    if not facts:
        return [], LLMUsage()

    overall_fact = next(
        (fact for fact in facts if fact.label.lower().startswith("overall ")),
        None,
    )
    if query_result_scope in {"single_row", "top_n"} and overall_fact is None:
        return build_deterministic_insights(facts), LLMUsage()

    facts_by_id = {fact.id: fact for fact in facts}
    total_usage = LLMUsage()
    last_error: str | None = None

    for _attempt in range(2):
        prompt_payload: dict[str, object] = {
            "facts": [fact.model_dump() for fact in facts],
        }
        if last_error:
            prompt_payload["previous_validation_error"] = last_error

        try:
            draft_list, usage = llm.generate_structured(
                system_prompt=INSIGHTS_SYSTEM_PROMPT,
                user_prompt=json.dumps(prompt_payload, ensure_ascii=False),
                response_model=InsightList,
                timeout_s=timeout_s,
            )
            total_usage.prompt_tokens += usage.prompt_tokens
            total_usage.completion_tokens += usage.completion_tokens
            total_usage.total_tokens += usage.total_tokens
        except (InvalidLLMOutputError, UpstreamLLMError, GatewayTimeoutError) as exc:
            last_error = str(exc)
            continue

        verified: list[RenderedInsight] = []
        errors: list[str] = []
        for draft in draft_list.insights[:5]:
            err = verify_insight_template(draft, facts_by_id)
            if err is not None:
                errors.append(err)
            else:
                verified.append(render_insight(draft, facts_by_id))

        if (
            not errors
            and query_result_scope in {"single_row", "top_n"}
            and overall_fact is not None
            and not any(overall_fact.id in item.fact_ids for item in verified)
        ):
            errors.append(
                f"Single-row or top-N insight must include comparison against '{overall_fact.id}'."
            )

        if errors:
            last_error = "; ".join(errors)
            continue

        if verified:
            return verified, total_usage
        last_error = "No valid insights were generated."

    return build_deterministic_insights(facts), total_usage
