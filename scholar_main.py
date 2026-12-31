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
BACH_CERT = "Bachelors/Certificate"  # Bachelors + Certificate are merged in the degree-level counts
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

# ---- household income model: edit these if your assumptions differ ----
INCOME_PERIOD = "month"   # are the income bands per "month" or per "year"?
INCOME_MIDPOINTS = {      # each band is replaced by its midpoint (the top band is an estimate)
    "Below 100,000": 50_000,
    "100,000 – 200,000": 150_000,
    "200,000 – 400,000": 300_000,
    "400,000 – 800,000": 600_000,      # new split bands (used once the form collects them)
    "800,000 – 1,000,000": 900_000,
    "400,000 – 1,000,000": 700_000,    # old combined band, kept for exports from before the split
    "Above 1,000,000": 1_200_000,
}
# Providers treated as digital / fintech rather than traditional banks (matched anywhere in the name, lowercase)
DIGITAL_PROVIDER_KEYWORDS = ["opay", "palmpay", "moniepoint", "kuda", "alat", "momo", "smartcash",
                             "carbon", "vfd", "paga", "fairmoney"]
TOP_BANKS = 10                 # how many traditional banks to list
FUNDING_CAP = 1_000_000        # fee amounts above this are left out of the "average excluding outliers" figures
TOP_REFERRERS = 10             # how many referrers to list in the top-referrers tables
FEEDING_MONTHS = 12            # feeding allowance is read as monthly; set to 1 if it is a yearly figure
PER_PERSON_HIGH = 20_000       # income per person per month below this = 4 need points
PER_PERSON_MED = 50_000        # below this = 2 need points
DISABILITY_PTS = 2             # extra need points for a scholar who reports a disability
MAX_NEED_SCORE = 10 + DISABILITY_PTS   # the original 0-10 scale plus the disability points
TIER_HIGH_SCORE, TIER_MED_SCORE = 6, 3   # need score cut-offs
MIN_CELL = 5                   # groups smaller than this are hidden / masked in cross-tabs
QUAL_RANK = {"none": 0, "primary": 1, "secondary": 2, "diploma": 3, "graduate": 4, "postgraduate": 5}

INCOME_ORDER = [
    "Below 100,000",
    "100,000 – 200,000",
    "200,000 – 400,000",
    "400,000 – 800,000",
    "800,000 – 1,000,000",
    "400,000 – 1,000,000",   # old combined band, only shown if scholars still have it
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
    # Bachelors and Certificate are reported together
    degree = degree.replace({"Bachelors": BACH_CERT, "Certificate": BACH_CERT})
    deg = dict(breakdown(degree, undisclosed=False))
    for label, key in [("bachelors/certificate", BACH_CERT), ("diploma", "Diploma"), ("masters", "Masters"),
                       ("doctorate", "Doctorate")]:
        L.append(f"Number of scholars doing {label}: {deg.get(key, 0)}")
    L.append("")

    section(L, "Number of scholars by state of residence", breakdown(state_res, undisclosed=False))
    section(L, "Number by field of study", breakdown(field, undisclosed=False))
    section(L, "Number by institution", breakdown(inst, undisclosed=False))
    inc1 = normalise_income(col(df, "Parent 1 income band"))
    inc2 = normalise_income(col(df, "Parent 2 income band"))
    section(L, "Income bandwidth for parent 1", breakdown(inc1, INCOME_ORDER, undisclosed=False))
    section(L, "Income bandwidth for parent 2", breakdown(inc2, INCOME_ORDER, undisclosed=False))
    combined = int((inc1 == "400,000 – 1,000,000").sum() + (inc2 == "400,000 – 1,000,000").sum())
    if combined:
        L.append(f"Note: {combined} answer(s) are in the old combined band 400,000 – 1,000,000. The form did not record "
                 "which half they fall in, so they cannot be split into 400,000 – 800,000 and 800,000 – 1,000,000.")
        L.append("")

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
                     (jd <= pd.Timestamp(report_date))).sum())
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
    # --- top referrers ---
    full_name = (col(df, "First name").fillna("").astype(str).str.strip() + " " +
                 col(df, "Last name").fillna("").astype(str).str.strip()).str.strip()
    email_l = col(df, "Email").astype(str).str.strip().str.lower()
    id_by_email = dict(zip(email_l, col(df, "Scholar ID")))
    if "Referred by" in df.columns or "Referrer email" in df.columns:
        rb_name = col(df, "Referred by")
        rb_mail = col(df, "Referrer email").astype(str).str.strip().str.lower()
        has_mail = ~blank(col(df, "Referrer email"))
        rkey = rb_mail.where(has_mail, rb_name.astype(str).str.strip().str.lower())
        named = ref & (has_mail | ~blank(rb_name))
        L.append(f"Referred scholars with a named referrer: {int(named.sum())} of {int(ref.sum())}")
        if named.any():
            d = pd.DataFrame({"key": rkey[named], "name": rb_name[named].map(
                lambda v: clean_text(v) if pd.notna(v) else None)})
            counts = d.groupby("key").size().sort_values(ascending=False, kind="stable")
            L.append(f"Different people who referred someone: {len(counts)}")
            L.append("")
            L.append(f"Top {min(TOP_REFERRERS, len(counts))} referrers (by scholars who signed up through them):")
            for i, (key, k) in enumerate(counts.head(TOP_REFERRERS).items(), 1):
                names = d.loc[d["key"] == key, "name"].dropna()
                who = names.mode().iloc[0] if len(names) else "Name not given"
                sid = id_by_email.get(key)
                where = f" [{sid}]" if sid else " [not in this export]"
                L.append(f"{i}. {who}{where}: {k} referred ({pct(int(k), int(named.sum()))} of all referrals)")
            L.append("")
    elif reffed.sum() > 0:
        top = reffed[reffed > 0].sort_values(ascending=False, kind="stable").head(TOP_REFERRERS)
        L.append(f"Top {len(top)} referrers (from the 'Scholars referred' count):")
        for i, (idx, k) in enumerate(top.items(), 1):
            L.append(f"{i}. {full_name[idx] or 'Name not given'} [{col(df, 'Scholar ID')[idx]}]: {int(k)} referred")
        L.append("")
    if visits.sum() > 0:
        vv = visits[visits > 0].sort_values(ascending=False, kind="stable").head(TOP_REFERRERS)
        L.append(f"Top {len(vv)} referral links by visits (sign-ups shown where known):")
        for i, (idx, k) in enumerate(vv.items(), 1):
            su = int(reffed[idx])
            L.append(f"{i}. {full_name[idx] or 'Name not given'} [{col(df, 'Scholar ID')[idx]}]: "
                     f"{int(k)} visits, {su} sign-ups ({pct(su, int(k))} of visits)")
        L.append("")
    ref_on = parse_dates(col(df, "Referred on")).dropna()
    if len(ref_on):
        mo = ref_on.dt.strftime("%Y-%m").value_counts().sort_index()
        section(L, "Referral sign-ups by month", list(mo.items()), pct_of=True)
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
    # disability (PWD) disaggregated by gender
    dis = col(df, "Disability status").where(~blank(col(df, "Disability status")), None)
    gcol = gender.where(~blank(gender), None).map(lambda v: clean_text(v) if pd.notna(v) else None).fillna("Gender not stated")
    dd = pd.DataFrame({"s": dis.map(lambda v: clean_text(v) if pd.notna(v) else None), "g": gcol}).dropna(subset=["s"])
    if len(dd):
        gcols = [g for g in ["Female", "Male"] if g in set(dd["g"])] + \
                [g for g in sorted(set(dd["g"])) if g not in ("Female", "Male", "Gender not stated")] + \
                (["Gender not stated"] if "Gender not stated" in set(dd["g"]) else [])
        ctd = pd.crosstab(dd["s"], dd["g"]).reindex(columns=gcols, fill_value=0)
        L.append("Disability status by gender:")
        for st in ctd.sum(axis=1).sort_values(ascending=False).index:
            L.append(f"{st}: " + ", ".join(f"{g} {int(ctd.loc[st, g])}" for g in gcols) + f" (total {int(ctd.loc[st].sum())})")
        L.append("")
        pwd = dd["s"].str.lower().str.startswith("yes")
        L.append("Persons with a disability (PWD) by gender:")
        L.append(f"Total PWD: {int(pwd.sum())} of {len(dd)} who answered ({pct(int(pwd.sum()), len(dd))})")
        for g in gcols:
            ans = int((dd["g"] == g).sum())
            k = int((pwd & (dd["g"] == g)).sum())
            L.append(f"{g}: {k} PWD of {ans} who answered ({pct(k, ans)}); "
                     f"{pct(k, int(pwd.sum()))} of all PWD")
        L.append("")
        dtype = col(df, "Disability type")
        dt = pd.DataFrame({"t": dtype.map(lambda v: clean_text(v) if pd.notna(v) and str(v).strip() else None),
                           "g": gcol}).dropna(subset=["t"])
        if len(dt):
            tcols = [g for g in gcols if g in set(dt["g"])]
            ctt = pd.crosstab(dt["t"], dt["g"]).reindex(columns=tcols, fill_value=0)
            L.append("Type of disability by gender:")
            for t in ctt.sum(axis=1).sort_values(ascending=False).index:
                L.append(f"{t}: " + ", ".join(f"{g} {int(ctt.loc[t, g])}" for g in tcols) + f" (total {int(ctt.loc[t].sum())})")
            L.append("")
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
    L.append("Funding requested, all entries before any cap (₦, as entered by scholars):")
    num_stats(L, "Tuition fees", tuition, money=True, indent="  ")
    num_stats(L, "Accommodation fees", accom, money=True, indent="  ")
    num_stats(L, "Feeding allowance", feed, money=True, indent="  ")
    big = int((pd.concat([tuition, accom, feed]).dropna() > 1_000_000).sum())
    if big:
        L.append(f"  Entries above ₦1,000,000 (check for typos): {big}")
    L.append("")
    L.append(f"Average funding requested, excluding amounts above ₦{FUNDING_CAP:,} "
             "(each type is filtered on its own, so a scholar with one very large amount keeps their other amounts):")
    for label, series in (("Tuition fees", tuition), ("Accommodation fees", accom), ("Feeding allowance", feed)):
        given = series.dropna()
        kept = given[given <= FUNDING_CAP]
        if len(kept):
            L.append(f"  {label}: mean ₦{kept.mean():,.0f} (n={len(kept)}, median ₦{kept.median():,.0f}; "
                     f"{len(given) - len(kept)} above the cap left out)")
        else:
            L.append(f"  {label}: no data")
    L.append("")
    all3 = pd.concat([tuition, accom, feed], axis=1).dropna()
    if len(all3):
        tot = all3.sum(axis=1)
        num_stats(L, "Tuition + accommodation + feeding (scholars who gave all three)", tot, money=True, indent="  ")
        L.append(f"  Combined request from those {len(all3)} scholars: ₦{tot.sum():,.0f}")
    L.append("")
    group_mean(L, "Tuition fees by institution (3+ scholars)", tuition, inst, min_n=3, top=8, money=True)

    # ---- payment details: traditional bank accounts and wallets ----
    def provider(s):
        """Provider name without bracketed text, e.g. 'Access Bank (Diamond)' -> 'Access Bank'."""
        return merge_variants(s.map(lambda v: re.sub(r"\(.*?\)", "", str(v)).strip() if pd.notna(v) else None))

    is_digital = lambda name: isinstance(name, str) and any(k in name.lower() for k in DIGITAL_PROVIDER_KEYWORDS)
    bank_name = provider(col(df, "Bank"))
    bank_no = col(df, "Bank account number")
    has_bank = ~blank(col(df, "Bank")) | ~blank(bank_no)
    has_wallet_cols = "Wallet provider" in df.columns or "Wallet account number" in df.columns
    wal_name = provider(col(df, "Wallet provider"))
    wal_no = col(df, "Wallet account number")
    has_wallet = (~blank(col(df, "Wallet provider")) | ~blank(wal_no)) if has_wallet_cols else pd.Series(False, index=df.index)
    yes = lambda name: col(df, name).astype(str).str.strip().str.lower().eq("yes")

    L.append("Payment details (bank accounts and wallets):")
    nb, nw = int(has_bank.sum()), int(has_wallet.sum())
    trad = has_bank & ~bank_name.map(is_digital)
    L.append(f"Scholars with a bank account entered: {nb} ({pct(nb, n)} of all scholars)")
    L.append(f"  Traditional banks: {int(trad.sum())}")
    L.append(f"  Digital / fintech providers entered as a bank account: {nb - int(trad.sum())}")
    if has_wallet_cols:
        L.append(f"Scholars with a wallet entered: {nw} ({pct(nw, n)} of all scholars)")
        L.append("")
        cover = pd.Series(["Both bank account and wallet" if b and w else "Bank account only" if b else
                           "Wallet only" if w else "Neither"
                           for b, w in zip(has_bank, has_wallet)], index=df.index)
        section(L, "Payment details coverage (all scholars)",
                breakdown(cover, ["Both bank account and wallet", "Bank account only", "Wallet only", "Neither"],
                          undisclosed=False), pct_of=True)
    else:
        L.append("")
    bv = int((yes("Bank account verified") & has_bank).sum())
    L.append(f"Bank accounts verified: {bv} of {nb} ({pct(bv, nb)}); not verified: {nb - bv}")
    if has_wallet_cols:
        wv = int((yes("Wallet account verified") & has_wallet).sum())
        L.append(f"Wallets verified: {wv} of {nw} ({pct(wv, nw)}); not verified: {nw - wv}")
        both = has_bank & has_wallet
        same = both & bank_no.astype(str).str.strip().eq(wal_no.astype(str).str.strip()) & ~blank(bank_no)
        if both.any():
            L.append(f"Scholars whose wallet number is the same as their bank account number: "
                     f"{int(same.sum())} of {int(both.sum())} who gave both")
    L.append("")
    if nb:
        section(L, f"Traditional banks used (top {TOP_BANKS}, share of traditional bank accounts)",
                breakdown(bank_name[trad], undisclosed=False), pct_of=True, top=TOP_BANKS)
        dig = has_bank & bank_name.map(is_digital)
        if dig.any():
            section(L, "Digital / fintech providers entered under Bank (counted as wallets-type, not traditional banks)",
                    breakdown(bank_name[dig], undisclosed=False), pct_of=True)
    if nw:
        section(L, "Wallet providers (all wallets entered)", breakdown(wal_name[has_wallet], undisclosed=False), pct_of=True)

    # ---- 6. Parent and household income insight ----
    L.append("6. PARENT AND HOUSEHOLD INCOME INSIGHT")
    L.append("-" * 40)
    per_year = 12 if INCOME_PERIOD == "month" else 1      # income -> yearly
    per_month = 1 if INCOME_PERIOD == "month" else 1 / 12  # income -> monthly
    TIERS = ["High need", "Medium need", "Lower need"]
    low = lambda s: s.astype(str).str.strip().str.lower()

    p1 = inc1.map(INCOME_MIDPOINTS)
    p2 = inc2.map(INCOME_MIDPOINTS)
    marital = low(col(df, "Parents' marital status"))
    no_p1 = low(col(df, "Parent 1 living")).eq("no")
    no_p2 = low(col(df, "Parent 2 living")).eq("no") | marital.isin(["widowed", "single", "divorced", "separated"])
    single_parent = no_p1 | no_p2

    # scholar reports a disability (blank / "No disability" = no)
    has_disability = low(col(df, "Disability status")).str.startswith("yes")

    any_inc = p1.notna() | p2.notna()
    household = (p1.fillna(0) + p2.fillna(0)).where(any_inc)  # per INCOME_PERIOD
    complete = any_inc & (p1.notna() | no_p1) & (p2.notna() | no_p2)
    n_par = (2 - (no_p1 & p1.isna()).astype(int) - (no_p2 & p2.isna()).astype(int)).clip(lower=1)
    sibs = pd.to_numeric(col(df, "Siblings"), errors="coerce")
    hh_size = sibs + 1 + n_par                       # scholar + siblings + parents
    per_person = (household * per_month / hh_size).where(complete)  # monthly, per person
    scored = per_person.notna()

    L.append("How this section works (settings are at the top of the script):")
    L.append(f"- Income bands are read as {INCOME_PERIOD}ly. Each band becomes its midpoint "
             f"(e.g. ₦100,000–₦200,000 = ₦150,000; 'Above ₦1,000,000' = ₦1,200,000).")
    L.append("- Household income = parent 1 + parent 2 (where reported). A household is 'complete' when each parent "
             "has either reported income or is known to be absent (deceased, widowed, single, divorced, separated).")
    L.append("- Household size = scholar + siblings + parents present. Income per person = household income / size.")
    L.append(f"- Need score (0–{MAX_NEED_SCORE}): income per person under ₦{PER_PERSON_HIGH:,} = 4 pts, under ₦{PER_PERSON_MED:,} = 2; "
             "each unemployed/retired parent = 1; parents' best education primary or none = 2, secondary = 1; "
             f"single/widowed/absent parent = 1; 4+ siblings = 1; scholar reports a disability = {DISABILITY_PTS}. "
             "A blank disability answer scores 0.")
    L.append(f"- Tiers: High need = {TIER_HIGH_SCORE}+ pts, Medium = {TIER_MED_SCORE}–{TIER_HIGH_SCORE - 1}, "
             f"Lower = under {TIER_MED_SCORE}. These cut-offs are not official poverty lines; adjust them as needed.")
    L.append("")

    # coverage
    L.append("Coverage (how much of the picture we can see):")
    L.append(f"Parent 1 income answered: {int(p1.notna().sum())} of {n} ({pct(int(p1.notna().sum()), n)})")
    L.append(f"Parent 2 income answered: {int(p2.notna().sum())} of {n} ({pct(int(p2.notna().sum()), n)})")
    L.append(f"Households with complete income information: {int(complete.sum())} ({pct(int(complete.sum()), n)})")
    partial = int((any_inc & ~complete).sum())
    L.append(f"Households with partial information (second parent unknown, so income is a lower bound): {partial}")
    L.append(f"Households scored for need (complete income and siblings known): {int(scored.sum())} ({pct(int(scored.sum()), n)})")
    L.append("")
    p2_status = pd.Series(
        ["Income reported" if r else ("No second parent / earner" if a else "Not answered")
         for r, a in zip(p2.notna(), no_p2)], index=df.index)
    section(L, "Parent 2 situation (all scholars)", breakdown(p2_status, undisclosed=False), pct_of=True)

    if not scored.any():
        L.append("Not enough complete household data to build need tiers yet.")
        L.append("")
    else:
        # household income picture
        hh = (household * per_month)[complete].dropna()
        L.append(f"Household income per month (complete households, n={len(hh)}): median ₦{hh.median():,.0f}, "
                 f"mean ₦{hh.mean():,.0f}")
        pp = per_person.dropna()
        L.append(f"Income per person per month (n={len(pp)}): median ₦{pp.median():,.0f}, mean ₦{pp.mean():,.0f}")
        L.append("")
        section(L, "Income per person per month",
                band_rows(pp, [0, 10_000, 20_000, 50_000, 100_000, 10 ** 12],
                          ["Under ₦10,000", "₦10,000–19,999", "₦20,000–49,999", "₦50,000–99,999", "₦100,000+"]),
                pct_of=True)

        # need score
        emp_bad = lambda s: low(s).isin(["unemployed", "retired"])
        emp_pts = emp_bad(col(df, "Parent 1 employment status")).astype(int) + \
            emp_bad(col(df, "Parent 2 employment status")).astype(int)
        q1 = col(df, "Parent 1 highest qualification").map(lambda v: QUAL_RANK.get(str(v).strip().lower()))
        q2 = col(df, "Parent 2 highest qualification").map(lambda v: QUAL_RANK.get(str(v).strip().lower()))
        best_q = pd.concat([q1, q2], axis=1).astype(float).max(axis=1)
        edu_pts = best_q.map(lambda r: 0 if pd.isna(r) else (2 if r <= 1 else 1 if r == 2 else 0))
        inc_pts = per_person.map(lambda x: 4 if x < PER_PERSON_HIGH else 2 if x < PER_PERSON_MED else 0)
        dis_pts = has_disability.astype(int) * DISABILITY_PTS
        score = (inc_pts + emp_pts + edu_pts + single_parent.astype(int) + (sibs >= 4).astype(int)
                 + dis_pts).where(scored)
        tier = score.map(lambda x: None if pd.isna(x) else
                         "High need" if x >= TIER_HIGH_SCORE else "Medium need" if x >= TIER_MED_SCORE else "Lower need")

        ns = int(scored.sum())
        section(L, f"Need tiers (of {ns} scored scholars)",
                [(t, int((tier == t).sum())) for t in TIERS], pct_of=True)
        L.append(f"Average need score: {score.mean():.1f} out of {MAX_NEED_SCORE}")
        L.append("")
        L.append("What is driving need (share of scored scholars):")
        drivers = [("Income under ₦%s per person per month" % f"{PER_PERSON_HIGH:,}", int((per_person < PER_PERSON_HIGH)[scored].sum())),
                   ("Income under ₦%s per person per month" % f"{PER_PERSON_MED:,}", int((per_person < PER_PERSON_MED)[scored].sum())),
                   ("At least one unemployed or retired parent", int((emp_pts > 0)[scored].sum())),
                   ("Parents' best education is secondary or lower", int((best_q <= 2)[scored].sum())),
                   ("Single, widowed or absent parent", int(single_parent[scored].sum())),
                   ("4 or more siblings", int((sibs >= 4)[scored].sum())),
                   ("Scholar reports a disability", int(has_disability[scored].sum()))]
        L.extend(f"{k}: {v} ({pct(v, ns)})" for k, v in drivers)
        L.append("")
        pwd_scored = scored & has_disability
        if pwd_scored.any():
            L.append(f"Scholars with a disability who were scored: {int(pwd_scored.sum())} "
                     f"(of whom {int((tier[pwd_scored] == 'High need').sum())} High need, "
                     f"{int((tier[pwd_scored] == 'Medium need').sum())} Medium need, "
                     f"{int((tier[pwd_scored] == 'Lower need').sum())} Lower need)")
            L.append("")

        # affordability
        cost_ta = tuition + accom
        cost_all = cost_ta + feed * FEEDING_MONTHS
        ann_inc = household * per_year
        L.append("Can families afford the request? (yearly cost requested / yearly household income)")
        for label, cost in (("Tuition + accommodation", cost_ta),
                            (f"Tuition + accommodation + feeding (feeding read as {FEEDING_MONTHS} month(s))", cost_all)):
            ratio = (cost / ann_inc).where(complete).replace([float("inf")], pd.NA).dropna().astype(float)
            if ratio.empty:
                L.append(f"{label}: not enough data")
                continue
            L.append(f"{label} (n={len(ratio)}): median request is {100 * ratio.median():.0f}% of yearly household income")
            L.extend(f"  {k}: {v} ({pct(v, len(ratio))})" for k, v in band_rows(
                ratio, [0, 0.25, 0.5, 1.0, 1e9],
                ["Under 25% of income", "25–49%", "50–99%", "100%+ (request exceeds household income)"]))
        L.append("")
        d = pd.DataFrame({"t": tier, "c": cost_ta}).dropna()
        if len(d):
            L.append("Tuition + accommodation requested, by need tier:")
            for t in TIERS:
                g = d[d["t"] == t]["c"]
                if len(g):
                    L.append(f"{t}: {len(g)} scholars, median ₦{g.median():,.0f}, total ₦{g.sum():,.0f}")
            L.append("")

        # cross views (small groups hidden)
        def tier_cross(title, grp):
            dd = pd.DataFrame({"g": grp, "t": tier}).dropna()
            L.append(f"{title}:")
            hidden = 0
            if dd.empty:
                L.append("(not enough data)")
            else:
                ct = pd.crosstab(dd["g"], dd["t"]).reindex(columns=TIERS, fill_value=0)
                for g in ct.sum(axis=1).sort_values(ascending=False).index:
                    tot = int(ct.loc[g].sum())
                    if tot < MIN_CELL:
                        hidden += 1
                        continue
                    cells = [f"{t.split()[0]} {int(ct.loc[g, t]) if ct.loc[g, t] >= MIN_CELL else f'<{MIN_CELL}'}" for t in TIERS]
                    L.append(f"{g}: " + ", ".join(cells) + f" (n={tot}, high need {pct(int(ct.loc[g, 'High need']), tot)})")
            if hidden:
                L.append(f"({hidden} group(s) with fewer than {MIN_CELL} scholars not shown)")
            L.append("")

        tier_cross("Need tier by zone of residence", zone(state_res))
        tier_cross("Need tier by zone of origin", zone(state_org))
        tier_cross("Need tier by gender", gender.where(~blank(gender), None))
        tier_cross("Need tier by degree level", degree)
        tier_cross("Need tier by institution", inst)
        group_mean(L, "Mean CGPA by need tier", cg_valid, tier, min_n=MIN_CELL, nd=2)

        # merit x need: how academic performance lines up with vulnerability
        labels = ["Below 2.0", "2.0–2.99", "3.0–3.49", "3.5–3.99", "4.0–4.49", "4.5–5.0"]
        cgb = pd.cut(cg_valid, bins=[0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.01], labels=labels, right=False)
        mn = pd.DataFrame({"b": cgb, "t": tier}).dropna()
        L.append("CGPA band by need tier (merit and need together):")
        if mn.empty:
            L.append("(not enough data)")
        else:
            ctm = pd.crosstab(mn["t"], mn["b"]).reindex(index=TIERS, columns=labels, fill_value=0)
            for t in TIERS:
                tot = int(ctm.loc[t].sum())
                if tot < MIN_CELL:
                    continue
                cells = [f"{b} {int(ctm.loc[t, b]) if ctm.loc[t, b] >= MIN_CELL else f'<{MIN_CELL}'}" for b in labels]
                L.append(f"{t} (n={tot}): " + ", ".join(cells))
            L.append("")
            strong = mn["b"].isin(labels[3:])  # CGPA 3.5 and above
            L.append("Share with a CGPA of 3.5 or above, by need tier (schools use 4.0 and 5.0 scales, so read with care):")
            for t in TIERS:
                g = mn[mn["t"] == t]
                if len(g) >= MIN_CELL:
                    k = int(strong[g.index].sum())
                    L.append(f"{t}: {k} of {len(g)} with a CGPA ({pct(k, len(g))})")
            hi = int((strong & (mn["t"] == "High need")).sum())
            L.append(f"Vulnerable high achievers (High need and CGPA 3.5 or above): {hi}")
        L.append("")

    # first-generation and income by zone (works with partial data)
    best_q_all = pd.concat([col(df, "Parent 1 highest qualification").map(lambda v: QUAL_RANK.get(str(v).strip().lower())),
                            col(df, "Parent 2 highest qualification").map(lambda v: QUAL_RANK.get(str(v).strip().lower()))],
                           axis=1).astype(float).max(axis=1)
    known_q = best_q_all.notna()
    if known_q.any():
        fg = int((best_q_all[known_q] < 4).sum())
        L.append(f"First-generation: neither parent has a degree: {fg} of {int(known_q.sum())} "
                 f"who gave parent education ({pct(fg, int(known_q.sum()))})")
        L.append("")
    if p1.notna().any():
        group_mean(L, "Parent 1 income per month by zone of residence (band midpoints)",
                   p1 * per_month, zone(state_res), min_n=MIN_CELL, money=True)

    # are the people who answered different from those who did not?
    L.append("Who answered the parent 1 income question vs who did not (to judge how far the results can be trusted):")
    cert_bach = degree.eq(BACH_CERT)
    for label, mask in (("Answered", p1.notna()), ("Did not answer", p1.isna())):
        k = int(mask.sum())
        g = gender[mask].where(~blank(gender[mask]), None).dropna().map(clean_text)
        z = zone(state_res)[mask].dropna()
        parts = [f"n={k}"]
        if len(g):
            parts.append(f"female {pct(int((g == 'Female').sum()), len(g))} of those who gave gender")
        if age_ok[mask].notna().any():
            parts.append(f"mean age {age_ok[mask].mean():.1f}")
        if len(z):
            parts.append(f"northern zones {pct(int(z.str.startswith('North').sum()), len(z))} of those with a state")
        if profile[mask].notna().any():
            parts.append(f"mean profile completion {profile[mask].mean():.0f}%")
        L.append(f"{label}: " + ", ".join(parts))
    L.append("Treat income findings as describing those who answered, not all scholars, if the two groups differ.")
    L.append("")
    L.append("Caveats: incomes are self-reported bands (not verified); 'Below ₦100,000' is a wide band; "
             "the period (monthly/yearly) and the feeding-allowance period are assumptions set at the top of the script.")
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