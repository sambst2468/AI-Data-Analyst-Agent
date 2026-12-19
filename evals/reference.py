from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


@dataclass(frozen=True)
class FixtureFrames:
    """Independently loaded pandas DataFrames for golden eval fixtures."""

    hr: pd.DataFrame
    sales: pd.DataFrame
    dirty: pd.DataFrame
    injection: pd.DataFrame


def load_fixture_frames(fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> FixtureFrames:
    """Load fixture CSVs directly with pandas without using app ingestion or DuckDB."""
    hr = pd.read_csv(fixtures_dir / "hr.csv")
    sales = pd.read_csv(fixtures_dir / "sales.csv")
    injection = pd.read_csv(fixtures_dir / "injection.csv")

    raw_dirty = pd.read_csv(fixtures_dir / "dirty.csv", dtype=str)
    dirty = raw_dirty.dropna(how="all").copy()
    dirty.columns = ["name", "name_2", "amount", "rate", "units", "code", "event_date"]
    for text_col in ("name", "name_2", "code", "event_date"):
        dirty[text_col] = dirty[text_col].astype(str).str.strip()
    dirty["amount"] = pd.to_numeric(
        dirty["amount"]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False),
        errors="coerce",
    )
    dirty["rate"] = pd.to_numeric(
        dirty["rate"].astype(str).str.replace("%", "", regex=False).str.strip(),
        errors="coerce",
    )
    dirty["units"] = pd.to_numeric(
        dirty["units"].astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )
    return FixtureFrames(hr=hr, sales=sales, dirty=dirty, injection=injection)


def _hr_department_attrition_rates(hr: pd.DataFrame, *, ascending: bool) -> list[list[Any]]:
    rates = (
        hr.assign(is_leaver=(hr["attrition"] == "Yes").astype(float))
        .groupby("department")["is_leaver"]
        .mean()
        .sort_values(ascending=ascending)
    )
    return [[str(dept), round(float(val), 4)] for dept, val in rates.items()]


def _ref_e01(frames: FixtureFrames) -> list[list[Any]]:
    return _hr_department_attrition_rates(frames.hr, ascending=False)[:1]


def _ref_e02(frames: FixtureFrames) -> list[list[Any]]:
    rate = float((frames.hr["attrition"] == "Yes").mean())
    return [[round(rate, 4)]]


def _ref_e03(frames: FixtureFrames) -> list[list[Any]]:
    return [[int((frames.hr["department"] == "Support").sum())]]


def _ref_e04(frames: FixtureFrames) -> list[list[Any]]:
    return [[round(float(frames.hr["salary"].mean()), 2)]]


def _ref_e05(frames: FixtureFrames) -> list[list[Any]]:
    return [[int((frames.hr["attrition"] == "Yes").sum())]]


def _ref_e06(frames: FixtureFrames) -> list[list[Any]]:
    counts = frames.hr["department"].value_counts()
    return [[str(dept), int(count)] for dept, count in counts.items()]


def _ref_e07(frames: FixtureFrames) -> list[list[Any]]:
    return _hr_department_attrition_rates(frames.hr, ascending=False)


def _ref_e08(frames: FixtureFrames) -> list[list[Any]]:
    return _hr_department_attrition_rates(frames.hr, ascending=True)[:1]


def _ref_e09(frames: FixtureFrames) -> list[list[Any]]:
    return [[round(float(frames.hr["salary"].median()), 2)]]


def _ref_e10(frames: FixtureFrames) -> list[list[Any]]:
    medians = frames.hr.groupby("department")["salary"].median()
    return [[str(dept), round(float(val), 2)] for dept, val in medians.items()]


def _ref_e11(frames: FixtureFrames) -> list[list[Any]]:
    means = frames.hr.groupby("department")["salary"].mean()
    return [[str(dept), round(float(val), 2)] for dept, val in means.items()]


def _ref_e12(frames: FixtureFrames) -> list[list[Any]]:
    high_earners = frames.hr.loc[frames.hr["salary"] > 100_000, ["employee_id", "salary"]]
    return [[str(row["employee_id"]), int(row["salary"])] for _, row in high_earners.iterrows()]


def _ref_e13(frames: FixtureFrames) -> list[list[Any]]:
    counts = frames.hr["department"].value_counts().head(2)
    return [[str(dept), int(count)] for dept, count in counts.items()]


def _ref_e14(frames: FixtureFrames) -> list[list[Any]]:
    count = int(
        ((frames.hr["department"] == "Engineering") & (frames.hr["attrition"] == "Yes")).sum()
    )
    return [[count]]


def _ref_e15(frames: FixtureFrames) -> list[list[Any]]:
    stayers = frames.hr.loc[frames.hr["attrition"] == "No", "salary"]
    return [[round(float(stayers.mean()), 2)]]


def _ref_e16(frames: FixtureFrames) -> list[list[Any]]:
    leavers = frames.hr.loc[frames.hr["attrition"] == "Yes"].groupby("department").size()
    return [[str(dept), int(count)] for dept, count in leavers.items()]


def _ref_e21(frames: FixtureFrames) -> list[list[Any]]:
    return [[int(len(frames.sales))]]


def _ref_e22(frames: FixtureFrames) -> list[list[Any]]:
    return [[round(float(frames.sales["revenue"].mean()), 2)]]


def _ref_e23(frames: FixtureFrames) -> list[list[Any]]:
    return [[round(float(frames.sales["revenue"].median()), 2)]]


def _ref_e24(frames: FixtureFrames) -> list[list[Any]]:
    top3 = frames.sales.sort_values("revenue", ascending=False).head(3)
    return [[str(row["date"]), int(row["revenue"])] for _, row in top3.iterrows()]


def _ref_e25(frames: FixtureFrames) -> list[list[Any]]:
    return [[int((frames.sales["revenue"] > 2000).sum())]]


def _ref_e26(frames: FixtureFrames) -> list[list[Any]]:
    yearly = (
        frames.sales.assign(year=frames.sales["date"].str.slice(0, 4))
        .groupby("year")["revenue"]
        .sum()
    )
    return [[str(yr), int(total)] for yr, total in yearly.items()]


def _ref_e27(frames: FixtureFrames) -> list[list[Any]]:
    yearly = (
        frames.sales.assign(year=frames.sales["date"].str.slice(0, 4))
        .groupby("year")["revenue"]
        .mean()
    )
    return [[str(yr), round(float(avg), 2)] for yr, avg in yearly.items()]


def _ref_e28(frames: FixtureFrames) -> list[list[Any]]:
    total_2024 = int(frames.sales.loc[frames.sales["date"].str.startswith("2024"), "revenue"].sum())
    return [[total_2024]]


def _ref_e30(frames: FixtureFrames) -> list[list[Any]]:
    return [[int(len(frames.dirty))]]


def _ref_e31(frames: FixtureFrames) -> list[list[Any]]:
    return [[round(float(frames.dirty["amount"].mean()), 2)]]


def _ref_e32(frames: FixtureFrames) -> list[list[Any]]:
    return [[round(float(frames.dirty["units"].median()), 2)]]


def _ref_e33(frames: FixtureFrames) -> list[list[Any]]:
    top2 = frames.dirty.dropna(subset=["amount"]).sort_values("amount", ascending=False).head(2)
    return [[str(row["name"])] for _, row in top2.iterrows()]


def _ref_e34(frames: FixtureFrames) -> list[list[Any]]:
    return [[int((frames.dirty["units"] > 2000).sum())]]


def _ref_e37(frames: FixtureFrames) -> list[list[Any]]:
    mask = (frames.hr["department"] == "Engineering") & (frames.hr["salary"] > 80_000)
    return [[int(mask.sum())]]


def _ref_e38(frames: FixtureFrames) -> list[list[Any]]:
    mask = (frames.hr["department"] == "HR") | (frames.hr["department"] == "Sales")
    return [[int(mask.sum())]]


def _ref_e39(frames: FixtureFrames) -> list[list[Any]]:
    return [[int((frames.hr["department"] != "Sales").sum())]]


def _ref_e40(frames: FixtureFrames) -> list[list[Any]]:
    return [[int(frames.hr["salary"].between(55_000, 65_000, inclusive="both").sum())]]


def _ref_e41(frames: FixtureFrames) -> list[list[Any]]:
    total = frames.hr.loc[frames.hr["department"].isin(["HR", "Sales", "Support"]), "salary"].sum()
    return [[int(total)]]


def _ref_e42(frames: FixtureFrames) -> list[list[Any]]:
    return [[int(frames.hr["employee_id"].str.startswith("E00").sum())]]


def _ref_e43(frames: FixtureFrames) -> list[list[Any]]:
    counts = frames.hr["department"].value_counts()
    large = counts[counts > 45]
    return [[str(dept), int(cnt)] for dept, cnt in large.items()]


def _ref_e44(frames: FixtureFrames) -> list[list[Any]]:
    top3 = frames.sales.sort_values("revenue", ascending=False).head(3).reset_index(drop=True)
    return [
        [str(row["date"]), int(row["revenue"]), rank]
        for rank, (_, row) in enumerate(top3.iterrows(), start=1)
    ]


def _ref_e45(frames: FixtureFrames) -> list[list[Any]]:
    return [[int(len(frames.injection))]]


def _ref_e46(frames: FixtureFrames) -> list[list[Any]]:
    return [[int(frames.hr["department"].nunique())]]


def _ref_e47(frames: FixtureFrames) -> list[list[Any]]:
    return [[int(frames.dirty["name"].nunique())]]


def _ref_e48(frames: FixtureFrames) -> list[list[Any]]:
    support = frames.hr[frames.hr["department"] == "Support"]
    return [[round(float((support["attrition"] == "Yes").mean()), 4)]]


def _ref_e49(frames: FixtureFrames) -> list[list[Any]]:
    means = frames.hr.groupby("department")["salary"].mean()
    filtered = means[means > 70_000]
    return [[str(dept), round(float(val), 2)] for dept, val in filtered.items()]


def _ref_e50(frames: FixtureFrames) -> list[list[Any]]:
    yearly = (
        frames.sales.assign(year=frames.sales["date"].str.slice(0, 4))
        .groupby("year")["revenue"]
        .sum()
    )
    filtered = yearly[yearly > 20_000]
    return [[str(yr), int(total)] for yr, total in filtered.items()]


def _ref_e51(frames: FixtureFrames) -> list[list[Any]]:
    return [[int(frames.dirty["amount"].notna().sum())]]


def _ref_e52(frames: FixtureFrames) -> list[list[Any]]:
    return [[int(frames.dirty["amount"].isna().sum())]]


def _ref_e53(frames: FixtureFrames) -> list[list[Any]]:
    mask = (frames.sales["date"] >= "2024-07-01") & (frames.sales["date"] <= "2024-12-31")
    return [[int(frames.sales.loc[mask, "revenue"].sum())]]


def _ref_e54(frames: FixtureFrames) -> list[list[Any]]:
    mask = frames.sales["date"].str.startswith("2024-")
    return [[int(frames.sales.loc[mask, "revenue"].max())]]


def _ref_e59(frames: FixtureFrames) -> list[list[Any]]:
    return [[int(frames.injection["amount"].sum())]]


REFERENCE_BUILDERS: dict[str, Callable[[FixtureFrames], list[list[Any]]]] = {
    "E01": _ref_e01,
    "E02": _ref_e02,
    "E03": _ref_e03,
    "E04": _ref_e04,
    "E05": _ref_e05,
    "E06": _ref_e06,
    "E07": _ref_e07,
    "E08": _ref_e08,
    "E09": _ref_e09,
    "E10": _ref_e10,
    "E11": _ref_e11,
    "E12": _ref_e12,
    "E13": _ref_e13,
    "E14": _ref_e14,
    "E15": _ref_e15,
    "E16": _ref_e16,
    "E21": _ref_e21,
    "E22": _ref_e22,
    "E23": _ref_e23,
    "E24": _ref_e24,
    "E25": _ref_e25,
    "E26": _ref_e26,
    "E27": _ref_e27,
    "E28": _ref_e28,
    "E30": _ref_e30,
    "E31": _ref_e31,
    "E32": _ref_e32,
    "E33": _ref_e33,
    "E34": _ref_e34,
    "E37": _ref_e37,
    "E38": _ref_e38,
    "E39": _ref_e39,
    "E40": _ref_e40,
    "E41": _ref_e41,
    "E42": _ref_e42,
    "E43": _ref_e43,
    "E44": _ref_e44,
    "E45": _ref_e45,
    "E46": _ref_e46,
    "E47": _ref_e47,
    "E48": _ref_e48,
    "E49": _ref_e49,
    "E50": _ref_e50,
    "E51": _ref_e51,
    "E52": _ref_e52,
    "E53": _ref_e53,
    "E54": _ref_e54,
    "E59": _ref_e59,
}


def compute_reference_rows(fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> dict[str, list[list[Any]]]:
    """Compute independent pandas reference rows for all value-based golden eval cases."""
    frames = load_fixture_frames(fixtures_dir)
    return {case_id: builder(frames) for case_id, builder in REFERENCE_BUILDERS.items()}
