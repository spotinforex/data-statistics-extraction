#!/usr/bin/env python3
"""Build the scholars report (.txt) from the scholars CSV export.

Part 1 follows your report template (same lines, same order).
Part 2 adds extra statistics: age profile, sign-up trend, onboarding funnel,
data completeness, demographics, education, CGPA, family background and finance.

Usage:
    python scholar_report.py scholars.csv                 # writes scholars_report_<date>_<uuid>.txt (new name every run)
    python scholar_report.py scholars.csv -o out.txt      # choose the output file
    python scholar_report.py scholars.csv --date 2026-10-17
    python scholar_report.py scholars.csv --active-only   # only Status == Active
    python scholar_report.py scholars.csv --template-only # skip part 2

Ages outside AGE_MIN..AGE_MAX (default 1..80) are dropped before any age statistic.

Requires: pandas  (pip install pandas)
"""
import argparse
import re
import uuid
from collections import Counter
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher

import pandas as pd

UNDISCLOSED = "Undisclosed"
AGE_MIN, AGE_MAX = 1, 80  # ages outside this range are treated as data errors

# Known spelling variants -> one canonical name (keys are lowercase).
# Add new ones here as you spot them in the report.
INSTITUTION_ALIASES = {
    "uniben": "University of Benin",
    "unical": "University of Calabar",
    "futo": "Federal University of Technology Owerri",
    "nou": "National Open University",
    "udus": "Usmanu Danfodiyo University Sokoto",
    "oou": "Olabisi Onabanjo University",
    "fulokoja": "Federal University Lokoja",
}

# Entries that are not real answers (lowercase); treated as blank for institution / field
JUNK_VALUES = {"none", "n/a", "na", "nil", "-", "not admitted yet", "not applicable"}

# State spellings -> canonical state (keys lowercase, after removing " state")
STATE_ALIASES = {
    "calabar": "Cross River",
    "crossriver": "Cross River",
    "cross river": "Cross River",
    "abuja": "FCT (Abuja)",
    "fct": "FCT (Abuja)",
    "fct (abuja)": "FCT (Abuja)",
    "akwa-ibom": "Akwa Ibom",
    "nassarawa": "Nasarawa",
}

ZONES = {
    "North Central": ["Benue", "Kogi", "Kwara", "Nasarawa", "Niger", "Plateau", "FCT (Abuja)"],
    "North East": ["Adamawa", "Bauchi", "Borno", "Gombe", "Taraba", "Yobe"],
    "North West": ["Jigawa", "Kaduna", "Kano", "Katsina", "Kebbi", "Sokoto", "Zamfara"],
    "South East": ["Abia", "Anambra", "Ebonyi", "Enugu", "Imo"],
    "South South": ["Akwa Ibom", "Bayelsa", "Cross River", "Delta", "Edo", "Rivers"],
    "South West": ["Ekiti", "Lagos", "Ogun", "Ondo", "Osun", "Oyo"],
}
STATE_TO_ZONE = {st.lower(): z for z, sts in ZONES.items() for st in sts}

INCOME_ORDER = [
    "Below 100,000",
    "100,000 – 200,000",
    "200,000 – 400,000",
    "400,000 – 1,000,000",
    "Above 1,000,000",
]


# ---------- generic helpers ----------
def col(df: pd.DataFrame, name: str) -> pd.Series:
    """Column by name; an all-empty column if this export doesn't have it."""
    return df[name] if name in df.columns else pd.Series([None] * len(df), index=df.index, dtype=object)


def blank(s: pd.Series) -> pd.Series:
    """True where a cell is empty / whitespace only."""
    return s.isna() | s.astype(str).str.strip().eq("")


def clean_text(v) -> str:
    return re.sub(r"\s+", " ", str(v)).strip()


def pct(n, total) -> str:
    return f"{100 * n / total:.1f}%" if total else "n/a"


def parse_dates(s: pd.Series) -> pd.Series:
    """Accepts 2026-10-12 and 10/12/2026 (M/D/YYYY) styles."""
    s = s.astype(str).str.strip()
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    us = pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")
    return iso.fillna(us)


def parse_cgpa(v):
    """Read a CGPA written in the usual messy ways.

    '3.5/5.0' -> 3.5   '4.60/5.00' -> 4.6   '4.00 as of 200 Level' -> 4.0
    '2:50' -> 2.5 (colon typed instead of a point)   'Awaiting results' -> None
    Returns (value, was_corrected).
    """
    if pd.isna(v):
        return (None, False)
    t = str(v).strip().replace(",", ".")
    corrected = False
    m = re.search(r"(\d+(?:[.:]\d+)?)\s*(?:/|out of)\s*\d+(?:\.\d+)?", t, flags=re.I) \
        or re.search(r"\d+(?:[.:]\d+)?", t)
    if not m:
        return (None, False)
    num = m.group(1) if m.lastindex else m.group(0)
    if ":" in num:
        num, corrected = num.replace(":", "."), True
    return (float(num), corrected)


def first_number(v):
    """First number found in text ('261,100' -> 261100, '4.00 as of 200L' -> 4.0)."""
    if pd.isna(v):
        return None
    m = re.search(r"\d+(?:\.\d+)?", str(v).replace(",", ""))
    return float(m.group()) if m else None


def breakdown(s: pd.Series, order=None, undisclosed=True) -> list[tuple[str, int]]:
    """Count values. Blanks become 'Undisclosed' (or are dropped)."""
    s = s.where(~blank(s), None)
    counts = Counter(clean_text(v) for v in s.dropna())
    if undisclosed:
        n = int(s.isna().sum())
        if n:
            counts[UNDISCLOSED] = n
    if order:
        rows = [(k, counts.pop(k)) for k in order if k in counts]
        rows += sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return rows
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def merge_variants(values: pd.Series, aliases=None, threshold=0.88) -> pd.Series:
    """Group spelling/case variants of the same name under one label.

    Uses an alias table first, then fuzzy matching on the lowercase text.
    The label shown is the most common original spelling in the group.
    """
    aliases = aliases or {}
    cleaned = values.map(lambda v: clean_text(v) if pd.notna(v) and str(v).strip()
                         and clean_text(v).lower() not in JUNK_VALUES else None)
    freq = Counter(v for v in cleaned if isinstance(v, str) and v)
    groups: list[list[str]] = []
    for name in sorted(freq, key=lambda n: -freq[n]):
        key = name.lower()
        for g in groups:
            if SequenceMatcher(None, key, g[0].lower()).ratio() >= threshold:
                g.append(name)
                break
        else:
            groups.append([name])
    label = {}
    for g in groups:
        best = aliases.get(g[0].lower()) or g[0]
        for name in g:
            label[name] = aliases.get(name.lower(), best)
    return cleaned.map(lambda v: label.get(v) if isinstance(v, str) and v else None)


def normalise_field(s: pd.Series) -> pd.Series:
    """'Medicine and Surgery (MBBS)' -> 'Medicine and surgery'; case-insensitive."""
    def fix(v):
        if pd.isna(v) or not str(v).strip():
            return None
        v = clean_text(re.sub(r"\(.*?\)", "", str(v)))
        return v[:1].upper() + v[1:].lower() if v else None
    return s.map(fix)


def normalise_state(s: pd.Series) -> pd.Series:
    def fix(v):
        if pd.isna(v) or not str(v).strip():
            return None
        v = re.sub(r"\s+state$", "", clean_text(v), flags=re.I).lower()
        return STATE_ALIASES.get(v, v.title() if v not in STATE_ALIASES.values() else v)
    return s.map(fix)


def normalise_income(s: pd.Series) -> pd.Series:
    def fix(v):
        if pd.isna(v) or not str(v).strip():
            return None
        v = str(v).replace("₦", "").replace("N", "")
        v = re.sub(r"\s*[-–—]\s*", " – ", v)
        return clean_text(v)
    return s.map(fix)


# ---------- output helpers ----------
def section(L, title, rows, pct_of=None, top=None):
    """Write 'title:' then 'label: count' lines. pct_of=True adds % of the listed total."""
    rows = list(rows)
    total = sum(v for _, v in rows)
    if top:
        rows = rows[:top]
    L.append(f"{title}:")
    for k, v in rows:
        L.append(f"{k}: {v}" + (f" ({pct(v, total)})" if pct_of else ""))
    L.append("")


def banner(L, title):
    L.append("=" * 60)
    L.append(title.upper())
    L.append("=" * 60)
    L.append("")


def num_stats(L, label, s, nd=1, money=False, indent=""):
    s = pd.Series(s).dropna()
    if s.empty:
        L.append(f"{indent}{label}: no data")
        return
    f = (lambda x: f"₦{x:,.0f}") if money else (lambda x: f"{x:,.{nd}f}")
    L.append(f"{indent}{label}: n={len(s)}, mean {f(s.mean())}, median {f(s.median())}, "
             f"min {f(s.min())}, max {f(s.max())}")


def band_rows(s, edges, labels):
    cut = pd.cut(pd.Series(s).dropna(), bins=edges, labels=labels, right=False)
    c = cut.value_counts().reindex(labels).fillna(0).astype(int)
    return list(c.items())


def group_mean(L, title, values, groups, min_n=1, top=None, nd=1, money=False):
    d = pd.DataFrame({"v": values, "g": groups}).dropna()
    g = d.groupby("g")["v"].agg(["count", "mean", "median"])
    g = g[g["count"] >= min_n].sort_values("count", ascending=False)
    if top:
        g = g.head(top)
    f = (lambda x: f"₦{x:,.0f}") if money else (lambda x: f"{x:,.{nd}f}")
    L.append(f"{title}:")
    if g.empty:
        L.append("(not enough data)")
    for name, r in g.iterrows():
        L.append(f"{name}: mean {f(r['mean'])}, median {f(r['median'])} (n={int(r['count'])})")
    L.append("")


def crosstab(L, title, rows_s, cols_s):
    d = pd.DataFrame({"r": rows_s, "c": cols_s}).dropna()
    L.append(f"{title}:")
    if d.empty:
        L.append("(not enough data)")
    else:
        ct = pd.crosstab(d["r"], d["c"])
        for r in ct.sum(axis=1).sort_values(ascending=False).index:
            L.append(f"{r}: " + ", ".join(f"{c} {ct.loc[r, c]}" for c in ct.columns) + f" (total {ct.loc[r].sum()})")
    L.append("")


# ---------- report ----------
def build_report(df: pd.DataFrame, report_date: date, template_only=False) -> str:
    L: list[str] = []
    n = len(df)

    joined = parse_dates(col(df, "Date joined"))
    this_month = int(((joined.dt.year == report_date.year) & (joined.dt.month == report_date.month)).sum())

    ordinal = lambda d: f"{d}{'th' if 11 <= d % 100 <= 13 else {1:'st',2:'nd',3:'rd'}.get(d % 10,'th')}"
    L.append(f"Date: {ordinal(report_date.day)} {report_date.strftime('%B %Y')}")
    L.append(f"Total number of scholars: {n}")

    gender = col(df, "Gender")
    section(L, "Gender of Scholars", breakdown(gender))

    verified = col(df, "Email verified").astype(str).str.strip().str.lower().eq("yes")
    setup = col(df, "Account setup complete").astype(str).str.strip().str.lower().eq("yes")

    L.append(f"Number of scholars joined this month : {this_month}")
    L.append(f"Email not verified: {int((~verified).sum())}")
    no_name = blank(col(df, "First name")) | blank(col(df, "Last name"))
    L.append(f"Account without names: {int(no_name.sum())}")
    L.append(f"Account without phone number: {int(blank(col(df, 'Phone')).sum())}")
    L.append(f"Account completed basic setup: {int(setup.sum())}")

    # institution: tertiary institution, falling back to sign-up institution
    tert = col(df, "Tertiary institution")
    inst_raw = tert.where(~blank(tert), col(df, "Institution at sign-up"))
    inst = merge_variants(inst_raw, INSTITUTION_ALIASES)
    L.append(f"Account with name of institution: {int(inst.notna().sum())}")
    field = merge_variants(normalise_field(col(df, "Field of study")))
    L.append(f"Account with field of study: {int(field.notna().sum())}")
    cgpa_text = col(df, "CGPA")
    cgpa_parsed = cgpa_text.map(parse_cgpa)
    cgpa_raw = cgpa_parsed.map(lambda t: t[0])
    cgpa_fixed = cgpa_parsed.map(lambda t: t[1])
    L.append(f"Account with CGPA: {int((~blank(col(df, 'CGPA'))).sum())}")
    state_res = normalise_state(col(df, "State of residence"))
    state_org = normalise_state(col(df, "State of origin"))
    L.append(f"Account with state of residence: {int(state_res.notna().sum())}")
    L.append(f"Account with state of origin: {int(state_org.notna().sum())}")

    # age: drop anything outside AGE_MIN..AGE_MAX before averaging
    age_all = pd.to_numeric(col(df, "Age"), errors="coerce")
    age_ok = age_all.where(age_all.between(AGE_MIN, AGE_MAX))
    ages = age_ok.dropna()
    L.append(f"Average age: {round(ages.mean())} years" if len(ages) else "Average age: n/a")
    L.append("")

    section(L, "Scholars Lives with who", breakdown(merge_variants(col(df, "Lives with"), threshold=0.95)))

    degree = col(df, "Current degree").where(~blank(col(df, "Current degree")), col(df, "Level of study"))
    degree = degree.map(lambda v: clean_text(v).title() if pd.notna(v) and str(v).strip() else None)
    deg = dict(breakdown(degree, undisclosed=False))
    for label, key in [("bachelors", "Bachelors"), ("diploma", "Diploma"), ("masters", "Masters"),
                       ("doctorate", "Doctorate"), ("certificate", "Certificate")]:
        L.append(f"Number of scholars doing {label}: {deg.get(key, 0)}")
    L.append("")

    section(L, "Number of scholars by state of residence", breakdown(state_res, undisclosed=False))
    section(L, "Number by field of study", breakdown(field, undisclosed=False))
    section(L, "Number by institution", breakdown(inst, undisclosed=False))
    inc1 = normalise_income(col(df, "Parent 1 income band"))
    inc2 = normalise_income(col(df, "Parent 2 income band"))
    section(L, "Income bandwidth for parent 1", breakdown(inc1, INCOME_ORDER, undisclosed=False))
    section(L, "Income bandwidth for parent 2", breakdown(inc2, INCOME_ORDER, undisclosed=False))

    sib = pd.to_numeric(col(df, "Siblings"), errors="coerce").dropna().astype(int)
    section(L, "Number of Siblings", sorted(sib.value_counts().items()))
    section(L, "Where did you hear about us",
            breakdown(merge_variants(col(df, "Heard about us"), threshold=0.9), undisclosed=False))

    lvl = col(df, "Current level of study").map(
        lambda v: clean_text(v).upper() if pd.notna(v) and str(v).strip() else None)
    section(L, "Current level of study", sorted(breakdown(lvl, undisclosed=False)))

    profile = pd.to_numeric(col(df, "Profile completion (%)"), errors="coerce")
    L.append(f"Total of those who completed profile: {int((profile >= 100).sum())}")
    L.append("")

    if template_only:
        return "\n".join(L).rstrip() + "\n"

    # =====================================================================
    # PART 2 – EXTRA STATISTICS
    # =====================================================================
    banner(L, "Additional statistics")

    # ---- 1. Age ----
    L.append("1. AGE PROFILE")
    L.append("-" * 40)
    missing_age = int(age_all.isna().sum())
    dropped = age_all[age_all.notna() & ~age_all.between(AGE_MIN, AGE_MAX)]
    L.append(f"Valid ages used (between {AGE_MIN} and {AGE_MAX}): {len(ages)} of {n}")
    L.append(f"Ages missing: {missing_age}")
    L.append(f"Ages dropped as out of range: {len(dropped)}"
             + (f" (values: {', '.join(f'{v:g}' for v in sorted(dropped))})" if len(dropped) else ""))
    if len(ages):
        L.append(f"Mean age: {ages.mean():.1f}   Median: {ages.median():.1f}   "
                 f"Youngest: {ages.min():g}   Oldest: {ages.max():g}   Std dev: {ages.std():.1f}")
        L.append(f"Most common age: {int(ages.mode().iloc[0])}")
    L.append("")
    section(L, "Age bands",
            band_rows(ages, [1, 18, 21, 24, 27, 31, 41, 81],
                      ["Under 18", "18–20", "21–23", "24–26", "27–30", "31–40", "41–80"]), pct_of=True)
    group_mean(L, "Mean age by gender", age_ok, gender.where(~blank(gender), None), nd=1)
    group_mean(L, "Mean age by degree level", age_ok, degree, nd=1)

    # ---- 2. Sign-ups & onboarding ----
    L.append("2. SIGN-UPS AND ONBOARDING")
    L.append("-" * 40)
    jd = joined.dropna()
    if len(jd):
        span = (jd.max() - jd.min()).days + 1
        L.append(f"First sign-up: {jd.min():%Y-%m-%d}   Latest sign-up: {jd.max():%Y-%m-%d}")
        L.append(f"Average sign-ups per day over that period: {len(jd) / span:.1f}")
        last7 = int(((jd > pd.Timestamp(report_date - timedelta(days=7))) &
                     (jd <= pd.Timestamp(report_date) + pd.Timedelta(days=1))).sum())
        L.append(f"Joined in the 7 days up to the report date: {last7}")
        top_day = jd.dt.date.value_counts().sort_index().sort_values(ascending=False, kind="stable").head(1)
        L.append(f"Busiest sign-up day: {top_day.index[0]} ({top_day.iloc[0]} sign-ups)")
        L.append("")
        wk = jd.dt.to_period("W").dt.start_time.dt.strftime("Week of %Y-%m-%d").value_counts().sort_index()
        section(L, "Sign-ups by week (Mon–Sun)", list(wk.items()), pct_of=True)
        mo = jd.dt.strftime("%Y-%m").value_counts().sort_index()
        section(L, "Sign-ups by month", list(mo.items()), pct_of=True)

    L.append("Onboarding funnel (share of all scholars):")
    for label, k in [("Signed up", n),
                     ("Email verified", int(verified.sum())),
                     ("Basic account setup complete", int(setup.sum())),
                     ("Profile started (more than 0%)", int((profile > 0).sum())),
                     ("Profile at least 50% complete", int((profile >= 50).sum())),
                     ("Profile 100% complete", int((profile >= 100).sum()))]:
        L.append(f"{label}: {k} ({pct(k, n)})")
    L.append("")
    if profile.notna().any():
        L.append(f"Profile completion: mean {profile.mean():.1f}%, median {profile.median():.0f}%")
        L.append("")
    section(L, "Profile completion bands",
            band_rows(profile, [0, 1, 25, 50, 75, 100, 101],
                      ["0%", "1–24%", "25–49%", "50–74%", "75–99%", "100%"]), pct_of=True)

    fields = {
        "Gender": gender, "Date of birth": col(df, "Date of birth"), "Phone": col(df, "Phone"),
        "Home address": col(df, "Home address"), "State of residence": state_res,
        "State of origin": state_org, "Institution": inst, "Field of study": field,
        "CGPA": col(df, "CGPA"), "Lives with": col(df, "Lives with"), "Siblings": col(df, "Siblings"),
        "Parent 1 income band": col(df, "Parent 1 income band"), "Tuition fees": col(df, "Tuition fees"),
        "Bank account": col(df, "Bank account number"), "Personal statement": col(df, "Personal statement"),
    }
    comp = sorted(((k, int((~blank(v)).sum())) for k, v in fields.items()), key=lambda kv: -kv[1])
    L.append("Data completeness (scholars who filled in each field):")
    L.extend(f"{k}: {v} ({pct(v, n)})" for k, v in comp)
    L.append("")

    ref = col(df, "Referred").astype(str).str.strip().str.lower().eq("yes")
    L.append(f"Scholars who signed up through a referral: {int(ref.sum())} ({pct(int(ref.sum()), n)})")
    reffed = pd.to_numeric(col(df, "Scholars referred"), errors="coerce").fillna(0)
    if reffed.sum() > 0:
        L.append(f"Scholars who referred at least one person: {int((reffed > 0).sum())}; "
                 f"total people referred by them: {int(reffed.sum())}; most by one scholar: {int(reffed.max())}")
    visits = pd.to_numeric(col(df, "Referral link visits"), errors="coerce").fillna(0)
    if visits.sum() > 0:
        L.append(f"Total referral link visits: {int(visits.sum())}")
    L.append("")
    if ref.any():
        section(L, "Referral sign-up method", breakdown(col(df, "Referral source"), undisclosed=False), pct_of=True)
    deact = ~blank(col(df, "Deactivation request")) if "Deactivation request" in df.columns else pd.Series(False, index=df.index)
    if "Deactivation reason" in df.columns:
        deact = deact | ~blank(col(df, "Deactivation reason"))
    L.append(f"Deactivation requests: {int(deact.sum())}")
    if deact.any():
        L.extend(f"  Reason: {r}" for r in col(df, "Deactivation reason")[deact].dropna().map(clean_text))
    L.append("")

    # ---- 3. Demographics ----
    L.append("3. DEMOGRAPHICS")
    L.append("-" * 40)
    gd = gender.where(~blank(gender), None).dropna().map(clean_text)
    section(L, "Gender (share of all scholars)", breakdown(gender), pct_of=True)
    if len(gd):
        L.append("Gender (share of those who disclosed): " +
                 ", ".join(f"{k} {pct(v, len(gd))}" for k, v in gd.value_counts().items()))
        L.append("")
    section(L, "Disability status", breakdown(col(df, "Disability status"), undisclosed=False), pct_of=True)
    section(L, "Employment status", breakdown(col(df, "Employment status"), undisclosed=False), pct_of=True)
    hc = col(df, "Has children")
    if hc.notna().any():
        section(L, "Scholars with children", breakdown(hc, undisclosed=False), pct_of=True)
    section(L, "Country of residence", breakdown(col(df, "Country of residence"), undisclosed=False), pct_of=True)

    zone = lambda s: s.map(lambda v: STATE_TO_ZONE.get(str(v).lower(), "Unmapped / non-Nigerian") if pd.notna(v) else None)
    section(L, "Geopolitical zone of residence", breakdown(zone(state_res), undisclosed=False), pct_of=True)
    section(L, "Geopolitical zone of origin", breakdown(zone(state_org), undisclosed=False), pct_of=True)
    section(L, "Top 10 states of origin", breakdown(state_org, undisclosed=False), top=10)
    both = state_org.notna() & state_res.notna()
    if both.any():
        moved = int((state_org[both] != state_res[both]).sum())
        L.append(f"Living in a different state from their state of origin: {moved} of {int(both.sum())} "
                 f"({pct(moved, int(both.sum()))})")
        L.append("")
    crosstab(L, "Degree level by gender", degree, gender.where(~blank(gender), None))

    # ---- 4. Education ----
    L.append("4. EDUCATION")
    L.append("-" * 40)
    section(L, "Highest qualification so far", breakdown(col(df, "Qualification"), undisclosed=False), pct_of=True)
    section(L, "Highest intended degree", breakdown(col(df, "Highest intended degree"), undisclosed=False), pct_of=True)
    section(L, "Secondary school type", breakdown(col(df, "Secondary school type"), undisclosed=False), pct_of=True)
    section(L, "Tertiary school type", breakdown(col(df, "Tertiary school type"), undisclosed=False), pct_of=True)
    section(L, "Tertiary study ongoing", breakdown(col(df, "Tertiary ongoing"), undisclosed=False), pct_of=True)
    eg = col(df, "Tertiary expected graduation").map(lambda v: str(v)[:4] if pd.notna(v) and str(v).strip() else None)
    section(L, "Expected graduation year", sorted(breakdown(eg, undisclosed=False)))
    section(L, "Grade classification", breakdown(col(df, "Grade classification"), undisclosed=False), pct_of=True)

    cg_valid = cgpa_raw.where(cgpa_raw.between(0.01, 5.0))
    entered = int((~blank(cgpa_text)).sum())
    usable = int(cg_valid.notna().sum())
    no_grade = entered - int(cgpa_raw.notna().sum())
    out_of_range = int(cgpa_raw.notna().sum()) - usable
    L.append(f"CGPA entries (every scholar who typed something): {entered}")
    L.append(f"  With a readable grade (e.g. 3.5, 3.5/5.0): {usable}")
    L.append(f"  Written as text with no grade yet (e.g. 'Awaiting results'): {no_grade}")
    if out_of_range:
        L.append(f"  Number found but outside 0–5 (not used in averages): {out_of_range}")
    if int(cgpa_fixed.sum()):
        L.append(f"  Read with a small correction (e.g. '2:50' read as 2.50): {int(cgpa_fixed.sum())}")
    num_stats(L, "CGPA", cg_valid, nd=2)
    L.append("Note: schools use 4.0 and 5.0 scales, so treat CGPA comparisons with care.")
    L.append("")
    section(L, "CGPA bands",
            band_rows(cg_valid, [0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.01],
                      ["Below 2.0", "2.0–2.99", "3.0–3.49", "3.5–3.99", "4.0–4.49", "4.5–5.0"]), pct_of=True)
    group_mean(L, "Mean CGPA by institution (3+ scholars)", cg_valid, inst, min_n=3, top=8, nd=2)
    group_mean(L, "Mean CGPA by gender", cg_valid, gender.where(~blank(gender), None), nd=2)

    # ---- 5. Family & finance ----
    L.append("5. FAMILY BACKGROUND AND FINANCE")
    L.append("-" * 40)
    section(L, "Parents' marital status", breakdown(col(df, "Parents' marital status"), undisclosed=False), pct_of=True)
    for p in ("Parent 1", "Parent 2"):
        section(L, f"{p} employment status", breakdown(col(df, f"{p} employment status"), undisclosed=False), pct_of=True)
        section(L, f"{p} highest qualification", breakdown(col(df, f"{p} highest qualification"), undisclosed=False), pct_of=True)
    for label, inc in (("Parent 1", inc1), ("Parent 2", inc2)):
        ans = int(inc.notna().sum())
        low = int(inc.isin(["Below 100,000", "100,000 – 200,000"]).sum())
        if ans:
            L.append(f"{label} earning below ₦200,000: {low} of {ans} who answered ({pct(low, ans)})")
    L.append("")
    if len(sib):
        L.append(f"Siblings: mean {sib.mean():.1f}, median {sib.median():.0f}, max {sib.max()}; "
                 f"4 or more siblings: {int((sib >= 4).sum())} ({pct(int((sib >= 4).sum()), len(sib))})")
        L.append("")

    tuition = col(df, "Tuition fees").map(first_number)
    accom = col(df, "Accommodation fees").map(first_number)
    feed = col(df, "Feeding allowance").map(first_number)
    L.append("Funding requested (₦, as entered by scholars; median is safer than mean if there are outliers):")
    num_stats(L, "Tuition fees", tuition, money=True, indent="  ")
    num_stats(L, "Accommodation fees", accom, money=True, indent="  ")
    num_stats(L, "Feeding allowance", feed, money=True, indent="  ")
    big = int((pd.concat([tuition, accom, feed]).dropna() > 1_000_000).sum())
    if big:
        L.append(f"  Entries above ₦1,000,000 (check for typos): {big}")
    all3 = pd.concat([tuition, accom, feed], axis=1).dropna()
    if len(all3):
        tot = all3.sum(axis=1)
        num_stats(L, "Tuition + accommodation + feeding (scholars who gave all three)", tot, money=True, indent="  ")
        L.append(f"  Combined request from those {len(all3)} scholars: ₦{tot.sum():,.0f}")
    L.append("")
    group_mean(L, "Tuition fees by institution (3+ scholars)", tuition, inst, min_n=3, top=8, money=True)

    bank = col(df, "Bank")
    if bank.notna().any():
        section(L, "Banks used (top 8)", breakdown(bank, undisclosed=False), pct_of=True, top=8)
        bv = col(df, "Bank account verified").astype(str).str.strip().str.lower().eq("yes")
        L.append(f"Verified bank accounts: {int(bv.sum())} ({pct(int(bv.sum()), n)} of all scholars)")
        L.append("")

    return "\n".join(L).rstrip() + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("-o", "--output")
    ap.add_argument("--date", help="report date YYYY-MM-DD (default: today)")
    ap.add_argument("--active-only", action="store_true", help="only count rows with Status == Active")
    ap.add_argument("--template-only", action="store_true", help="write only the template lines (part 1)")
    a = ap.parse_args()

    df = pd.read_csv(a.csv, encoding="utf-8-sig", dtype=str, keep_default_na=False, na_values=[""])
    if a.active_only:
        df = df[df["Status"].astype(str).str.strip().str.lower() == "active"]
    d = datetime.strptime(a.date, "%Y-%m-%d").date() if a.date else date.today()
    out = a.output or f"scholars_report_{d.isoformat()}_{uuid.uuid4().hex[:8]}.txt"
    text = build_report(df, d, template_only=a.template_only)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()