#!/usr/bin/env python3
"""AfroScholars sponsor-deck figures: Excel export -> text file.

Usage:  python afroscholars_insights.py data.xlsx [insights.txt]
Every run adds a unique ID to the file names, e.g. insights_<id>.txt
Needs:  pip install pandas openpyxl
"""
import re, sys, unicodedata, uuid, warnings
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="This pattern is interpreted")

if len(sys.argv) < 2:
    sys.exit(__doc__)
SOURCE = sys.argv[1]
REPORT_ID = uuid.uuid4().hex
base = Path(sys.argv[2] if len(sys.argv) > 2 else f"afroscholars_insights_{date.today()}.txt")
# the ID goes into the file name, so a new run never overwrites an earlier report
OUT = str(base.with_name(f"{base.stem}_{REPORT_ID}{base.suffix or '.txt'}"))
d = pd.read_excel(SOURCE)

# ---------------- NEED SCORE SETTINGS ----------------
# ASSUMED values: the formula did not include them. Replace with your own.
PER_PERSON_HIGH = 25_000   # income per person per month below this: 4 points
PER_PERSON_MED = 50_000    # below this: 2 points
DISABILITY_PTS = 2
TIER_HIGH_SCORE = 6
TIER_MED_SCORE = 3
BAND_MIDPOINT = {"Below ₦100,000": 50_000, "₦100,000 - ₦200,000": 150_000, "₦200,000 - ₦400,000": 300_000,
                 "₦400,000 - ₦1,000,000": 700_000, "Above ₦1,000,000": 1_500_000}
QUAL_RANK = {"none": 0, "primary": 1, "secondary": 2, "diploma": 3, "graduate": 4, "postgraduate": 5}
INCOME_IS_MONTHLY = True
MAX_NEED_SCORE = 4 + 2 + 2 + 1 + 1 + DISABILITY_PTS
TIERS = ["High need", "Medium need", "Lower need"]

REQUIRED = ["Gender", "Age", "State of origin", "State of residence", "Institution", "Field of study",
            "CGPA", "Current level of study", "Parent 1 income band", "Parent 2 income band",
            "Parent 1 living", "Parent 2 living", "Parent 1 employment status", "Lives with",
            "Parent 1 highest qualification", "Parent 2 highest qualification",
            "Parent 2 employment status", "Parents' marital status", "Siblings", "Leadership contribution",
            "Activities", "Personal statement", "Describes themselves as", "Disability status",
            "Disability type", "Tuition fees", "Accommodation fees", "Feeding allowance"]
missing = [c for c in REQUIRED if c not in d.columns]
if missing:
    sys.exit("Missing columns in the Excel file: " + ", ".join(missing))

# ---------------- cleaning and classification rules (edit these as new spellings appear) ----------------
def norm(x): return '' if pd.isna(x) else re.sub(r'\s+',' ',unicodedata.normalize('NFKC',str(x))).strip().lower()
# fields
def field(x):
    s=norm(x)
    if not s: return (None,None)
    h=lambda *k:any(i in s for i in k)
    A='Arts, Education & Social Sciences';M='Medical & Health Sciences';G='Agriculture & Agribusiness';S='STEM'
    if len(s)>80: return ('Unclassified',None)
    if h('educat','eduaction','guidance','woodwork'): return (A,'Education')
    if 'nursing' in s: return (M,'Nursing')
    if h('veterinary'): return (G,'Veterinary Medicine')
    if h('mbbs','medicine and surgery') or s in('medicine','surgeon'): return (M,'Medicine & Surgery')
    if h('medical lab'): return (M,'Medical Lab Science')
    if h('pharmacology'): return (M,'Other health sciences')
    if h('pharm'): return (M,'Pharmacy')
    if h('dentist'): return (M,'Dentistry')
    if h('physiother','medical rehab'): return (M,'Physiotherapy')
    if h('public health','environmental health'): return (M,'Public Health')
    if h('radiograph','anatomy','physiology','optometry','nutrition','biomedical','health information','emergency medical','health care') and not h('plant'): return (M,'Other health sciences')
    if h('agri','agron','food sci','animal','crop','fisher','forestry'): return (G,'Agriculture')
    if h('history','classics'): return (A,'Humanities & social science')
    if 'law' in s or h('crimin','international','public admin','political','peace and'): return ('Law & Governance','Law & Governance')
    if h('actuar','insurance','risk'): return ('Insurance & Actuarial','Insurance & Actuarial')
    if h('account','accouting','audit','banking','finance','econom','taxation'): return ('Accounting & Finance','Accounting & Finance')
    if h('comput','software','data sci','cyber','information tech','business information'): return (S,'Computing & Data')
    if h('engineer','mechatron','aircraft','electrical','building tech'): return (S,'Engineering')
    if h('math','statist','physics','geophys','geolog','telecom'): return (S,'Maths, Physics & Earth Sci.')
    if h('biochem','microbio','biolog','biotech','botany','genotype','marine sci','forensic','science laboratory'): return (S,'Life & Biological Sci.')
    if h('chemistry'): return (S,'Chemistry')
    if h('environmental','quantity survey','renewable'): return (S,'Environment & Built')
    if h('business','market','logistic','human resource','employment rel','entrepreneur','management') and not h('library'): return ('Business & Management','Business & Management')
    if h('communica','sociolog','psycholog','architect','creative','english','art','linguist','religio','library','media','journal','philosoph','arabic','language','geograph','hospitality','public relations','building'): return (A,'Humanities & social science')
    return ('Unclassified',None)
t=d['Field of study'].map(field); d['seg']=t.str[0]; d['sub']=t.str[1]
# states
Z={'North-Central':['Benue','Kogi','Kwara','Nasarawa','Niger','Plateau','FCT'],'North-East':['Adamawa','Bauchi','Borno','Gombe','Taraba','Yobe'],'North-West':['Jigawa','Kaduna','Kano','Katsina','Kebbi','Sokoto','Zamfara'],'South-East':['Abia','Anambra','Ebonyi','Enugu','Imo'],'South-South':['Akwa Ibom','Bayelsa','Cross River','Delta','Edo','Rivers'],'South-West':['Ekiti','Lagos','Ogun','Ondo','Osun','Oyo']}
ZM={s:z for z,l in Z.items() for s in l}
alias={'abuja':'FCT','fct':'FCT','maiduguri':'Borno','bron':'Borno','jere':'Borno','gubio':'Borno','damboa':'Borno','ilorin':'Kwara','ibadan':'Oyo','saki':'Oyo','akure':'Ondo','abeokuta':'Ogun','ijebu':'Ogun','ifo':'Ogun','owerri':'Imo','isiala mbano':'Imo','uyo':'Akwa Ibom','akwaibom':'Akwa Ibom','port harcourt':'Rivers','porthacourt':'Rivers','portharcourt':'Rivers','poetharcourt':'Rivers','portarcourt':'Rivers','portharcout':'Rivers','river':'Rivers','choba':'Rivers','aba':'Abia','umuahia':'Abia','benin city':'Edo','awka':'Anambra','nnewi':'Anambra','uli':'Anambra','abakaliki':'Ebonyi','otupko':'Benue','jalingo':'Taraba','birnin kebbi':'Kebbi','jega':'Kebbi','calabar':'Cross River','crossriver':'Cross River','cross rivers':'Cross River','ogunstate':'Ogun','kwale':'Delta','isoko':'Delta','ezza':'Ebonyi','ganjuwa':'Bauchi','bukuru':'Plateau','riverstate':'Rivers','lago':'Lagos','logos':'Lagos','ilawe ekiti':'Ekiti','ogun sate':'Ogun','imo stare':'Imo','osun start':'Osun','gwagwalada':'FCT','maraba':'Nasarawa'}
def state(x):
    s=norm(x)
    if not s: return None
    for st in sorted(ZM,key=len,reverse=True):
        if re.search(r'\b'+st.lower()+r'\b',s): return st
    for k in sorted(alias,key=len,reverse=True):
        if re.search(r'\b'+k+r'\b',s): return alias[k]
    return None
d['so']=d['State of origin'].map(state); d['sr']=d['State of residence'].map(state)
d['zone']=d['so'].map(ZM); d['rzone']=d['sr'].map(ZM)
# institutions: (pattern, canonical, type)
F='Federal University';S_='State University';P='Private University';PO='Polytechnic';C='College of Education';H='Health college / teaching hospital'
R=[(r'sikiru adetona',None,'College of Education'),
(r'funaab|federal university of agriculture,? abeokuta','Fed. Univ. of Agriculture, Abeokuta','Federal University'),
(r'futo\b|federal university of technology,? ?owerri','Fed. Univ. of Technology, Owerri','Federal University'),
(r'calabar(?!.*cross)','University of Calabar','Federal University'),(r'of maiduguri','University of Maiduguri','Federal University'),(r'ahmadu bello','Ahmadu Bello University','Federal University'),(r'technology,? ?minna','Fed. Univ. of Technology, Minna','Federal University'),
(r'secondary|sec\. school|boys college|government college|senior academy|staff school|st\. mary|great golden',None,'Not tertiary'),
(r'polytech|poly in|yaba ?(college|tech)|yabatech',None,PO),(r'college of educ|college of arabic|marianna',None,C),
(r'college of (nursing|health)|health sciences and technology|teaching hospital',None,H),
(r'lagos state|lasu|lasucom','Lagos State University (all campuses)',S_),(r'rivers state uni','Rivers State University',S_),
(r'state university of medical and applied|sumas','State Univ. of Medical & Applied Sciences',S_),
(r'kashi|khashim|kashem|kashmir','Kashim Ibrahim University',S_),
(r'odume|ojukwu|ojumegwu|coou|anambra state uni|university of igbariam|ansu','Chukwuemeka Odumegwu Ojukwu University',S_),
(r'olabisi|\boou\b','Olabisi Onabanjo University',S_),(r'abia state uni|abai state|absu','Abia State University',S_),
(r'(kwara|delta|ekiti|osun|imo|borno|kaduna|gombe|benue|taraba|bauchi|adamawa|nasarawa|plateau|akwa ibom|sokoto|enugu) state|esut|ebon[yi]+ ?state|ebony|medical sciences|bayelsa medical|north ?west university sokoto|lautech|ladoke|adekunle ajasin|moses orshio|prince abubakar|ondo state|yar.adua|dangote|niger delta|university of delta|unidel|southern delta|dennis osadebay|badamasi|agagu|cross river|olumilua|sa.?adu|confluence|ilesa|tai solarin uni|university of kebbi',None,S_),
(r'babcock|bingham|fountain|augustine|pan atlantic|gregory|igbi?n[ie]d|wellspring|venite|british canadian|miva|maryam|northwest university',None,P),
(r'port ?-?h|porth|portar|uniport','University of Port Harcourt',F),
(r'university of (the )?lagos|unilag|college of medicine','University of Lagos',F),
(r'open university|noun','National Open University',F),
(r'university of i?l+orin|university ilorin|unilorin','University of Ilorin',F),
(r'ibadan','University of Ibadan',F),(r'of benin|uniben|univers\w+ of benin','University of Benin',F),
(r'university of nigeria|unn\b','University of Nigeria, Nsukka/Enugu',F),
(r'(birni?n|brinin|birni) ?,? ?kebbi|fubk|birinin','Federal University Birnin Kebbi',F),
(r'tafa|atbu','Abubakar Tafawa Balewa University',F),(r'usu?mu?a?n','Usmanu Danfodiyo University',F),
(r'uyo','University of Uyo',F),(r'azik|unizik|nnamdi','Nnamdi Azikiwe University',F),(r'obafemi','Obafemi Awolowo University',F),
(r'technology,? ?(chnology )?akure','Federal Univ. of Technology, Akure',F),
(r'federal|fulokoja|funaab|futo|fuo |ahmadu bello|bayero|calabar|maiduguri|university of abuja|of jos|michael okpara|micheal okpara|michael okapra|air ?force|army university|modibbo|joseph sarwuan|alex e|alec e|alvan|mbarara',None,F),
]
def inst(x):
    if pd.isna(x) or x==0: return (None,None)
    s=norm(x)
    for p,n,t in R:
        if re.search(p,s):
            if t=='Not tertiary': return (None,t)
            return (n or s.title().strip(' .'),t)
    return (None,'Unclassified / foreign')
t=d['Institution'].map(inst); d['inst']=t.str[0]; d['itype']=t.str[1]
d['age']=d['Age'].where(d['Age'].between(14,60))
d['ageb']=pd.cut(d['age'],[0,17,21,25,30,99],labels=['Under 18','18–21','22–25','26–30','Over 30'])
def cg(x):
    if pd.isna(x): return np.nan
    m=re.match(r'\s*(\d+(?:\.\d+)?)\s*(?:/\s*(\d+(?:\.\d+)?))?',str(x))
    if not m: return np.nan
    v=float(m[1]); 
    if m[2] and float(m[2])!=5: return np.nan
    return v if 0<v<=5 else np.nan
d['cg']=d['CGPA'].map(cg)
d['stand']=pd.cut(d['cg'],[0,2.395,3.495,4.495,5.01],labels=['Below 2.40','2:2 (2.40–3.49)','2:1 (3.50–4.49)','First (4.50–5.00)'])
d['level']=d['Current level of study'].replace({'ND1':'ND/HND','ND2':'ND/HND','HND1':'ND/HND','HND2':'ND/HND'})
# household income / need
dead=lambda c:d[c].isin(['Deceased','No'])
d['d1']=dead('Parent 1 living');d['d2']=dead('Parent 2 living')
d['orph2']=d.d1&d.d2
d['orph1']=(d.d1^d.d2)
d['single']=d['Lives with'].isin(['Mother','Father'])
q=['Parent 1 highest qualification','Parent 2 highest qualification']
has=d[q].notna().any(axis=1); hi=d[q].isin(['Graduate','Postgraduate','Diploma']).any(axis=1)
d['firstgen']=(has&~hi).where(has)
# need score
p1 = d['Parent 1 income band'].map(BAND_MIDPOINT)
p2 = d['Parent 2 income band'].map(BAND_MIDPOINT)
household = p1.fillna(0) + p2.fillna(0)
if not INCOME_IS_MONTHLY:
    household = household / 12
sibs = pd.to_numeric(d['Siblings'], errors='coerce').where(lambda x: x.between(0, 20))
size = 1 + sibs + 2 - d.d1.astype(int) - d.d2.astype(int)     # student + siblings + living parents
scored = (p1.notna() | p2.notna()) & sibs.notna()
per_person = household / size
emp_bad = lambda c: d[c].map(norm).isin(['unemployed', 'retired']).astype(int)
emp_pts = emp_bad('Parent 1 employment status') + emp_bad('Parent 2 employment status')
q1 = d['Parent 1 highest qualification'].map(lambda v: QUAL_RANK.get(norm(v)))
q2 = d['Parent 2 highest qualification'].map(lambda v: QUAL_RANK.get(norm(v)))
best_q = pd.concat([q1, q2], axis=1).astype(float).max(axis=1)
edu_pts = best_q.map(lambda r: 0 if pd.isna(r) else (2 if r <= 1 else 1 if r == 2 else 0))
inc_pts = per_person.map(lambda x: 4 if x < PER_PERSON_HIGH else 2 if x < PER_PERSON_MED else 0)
single_parent = d["Parents' marital status"].map(norm).isin(['single', 'widowed', 'separated', 'divorced']) | d.d1 | d.d2
dis_pts = (d['Disability status'] == 'Yes, I have a disability').astype(int) * DISABILITY_PTS
d['score'] = (inc_pts + emp_pts + edu_pts + single_parent.astype(int) + (sibs >= 4).astype(int) + dis_pts).where(scored)
d['tier'] = d['score'].map(lambda x: None if pd.isna(x) else
                           'High need' if x >= TIER_HIGH_SCORE else 'Medium need' if x >= TIER_MED_SCORE else 'Lower need')
# activities
txt=(d['Leadership contribution'].fillna('')+' '+d['Activities'].fillna('')+' '+d['Personal statement'].fillna('')+' '+d['Describes themselves as'].fillna('')).str.lower()
tags={'Student/organisation leader':r'president|head (boy|girl)|prefect|secretary|coordinator|class rep|\bpro\b|p\.r\.o|director of|auditor|student union|\bsug\b',
'Volunteer / community impact':r'volunteer|outreach|community service|ngo\b|charity','Tech builder / innovator':r'coding|programm|developer|software|robotic|web design|built an? (app|website)',
'Entrepreneur':r'my business|own business|entrepreneur(?!ship unit)|i sell|trading|fashion design','Athlete':r'football|athlet|basketball|volleyball|sports?\b'}
d['hastext']=txt.str.strip()!=''
for k,p in tags.items(): d[k]=txt.str.contains(p)
d['female']=d.Gender=='Female'
d['pwd']=d['Disability status']=='Yes, I have a disability'
def money(c,lo,hi):
    def f(x):
        if pd.isna(x): return np.nan
        s=str(x).strip().replace('₦','').replace(' ','')
        if not re.fullmatch(r'\d+(\.\d+)?|\d{1,3}(,\d{3})+(\.\d+)?',s): return np.nan
        v=float(s.replace(',',''))
        return v if lo<=v<=hi else np.nan
    return d[c].map(f)
d['tuition']=money('Tuition fees',10000,5000000);d['accom']=money('Accommodation fees',5000,2000000);d['feed']=money('Feeding allowance',1000,500000)

# ---------------- report ----------------
HIGH = ["High need"]
lines = []
def out(text=""): lines.append(text)
def title(text): out(); out(text.upper()); out("-" * len(text))
def of(hit, known): return f"{int(hit.sum()):,} of {int(known.sum()):,}"
def money(s): return f"NGN {s.median():,.0f} (n={s.count()})" if s.count() else "-"

def stats(name, s):
    """One line per group. Groups under 5 show a headcount only, to protect privacy."""
    if len(s) < 5:
        out(f"{name}: students {'0' if not len(s) else 'fewer than 5'}")
        return
    out(f"{name}: students {len(s):,} | female {int(s.female.sum()):,} | male {int((s.Gender == 'Male').sum()):,}"
        f" | First/2:1 {of(s.cg >= 3.495, s.cg.notna())} | high need {of(s.tier.isin(HIGH), s.tier.notna())}"
        f" | median tuition {money(s.tuition)}")

def counts(s, mask_small=False):
    for name, n in s.value_counts().items():
        out(f"  {name}: {'fewer than 5' if mask_small and n < 5 else f'{n:,}'}")

high = d.tier.isin(HIGH)
merit = d.cg >= 3.495
health = d.seg == "Medical & Health Sciences"
stem = d.seg == "STEM"
known_field = d.seg.notna() & (d.seg != "Unclassified")

out("AfroScholars insights")
out(f"Report ID: {REPORT_ID}")
out(f"Source file: {SOURCE}")
out(f"Generated: {date.today()}")
out("First/2:1 and high need are counted only among students who gave that data.")
out(f"High need = need score of {TIER_HIGH_SCORE} or more out of {MAX_NEED_SCORE}. Data is self-reported.")

title("Audience")
out(f"Student records: {len(d):,}")
out(f"Female: {of(d.female, d.Gender.notna())} | Male: {of(d.Gender == 'Male', d.Gender.notna())}")
out(f"Aged 18-25: {of(d.age.between(18, 25), d.age.notna())}")
out(f"First Class or 2:1: {of(merit, d.cg.notna())}")
out(f"High need: {of(high, d.tier.notna())}")
out(f"Federal universities: {of(d.itype == 'Federal University', d.itype.notna())}")
out(f"State universities: {of(d.itype == 'State University', d.itype.notna())}")
out("By zone of origin:")
counts(d.zone)

title("Need score")
ns = int(scored.sum())
out(f"Scored students (gave parental income and siblings): {ns:,} of {len(d):,}")
for t in TIERS:
    out(f"{t}: {int((d.tier == t).sum()):,} of {ns:,}")
out(f"Average need score: {d.score.mean():.1f} out of {MAX_NEED_SCORE}")
out("What is driving need (among scored students):")
for label, mask in [
    (f"Income under NGN {PER_PERSON_HIGH:,} per person per month", per_person < PER_PERSON_HIGH),
    (f"Income under NGN {PER_PERSON_MED:,} per person per month", per_person < PER_PERSON_MED),
    ("At least one unemployed or retired parent", emp_pts > 0),
    ("Parents' best education is secondary or lower", best_q <= 2),
    ("Single, widowed or absent parent", single_parent),
    ("4 or more siblings", sibs >= 4),
    ("Reports a disability", d.pwd),
]:
    out(f"  {label}: {int((mask & scored).sum()):,}")

title("Health")
out(f"Known field of study: {int(known_field.sum()):,}")
stats("All health", d[health])
for name in d[health]["sub"].value_counts().index:
    stats(name, d[health & (d["sub"] == name)])

title("STEM")
stats("All STEM", d[stem])
stats("Engineering", d[stem & (d["sub"] == "Engineering")])
stats("Computing & Data", d[stem & (d["sub"] == "Computing & Data")])
stats("Women in STEM", d[stem & d.female])
stats("Men in STEM", d[stem & (d.Gender == "Male")])

title("Finance, law and insurance")
for name in ["Accounting & Finance", "Law & Governance", "Insurance & Actuarial"]:
    stats(name, d[d.seg == name])

for heading, group in [("Women on the app", d[d.female]), ("First generation (no parent above secondary)", d[d.firstgen == True])]:
    title(heading)
    stats("All", group)
    out("By field:")
    counts(group.seg)

title("Students with disabilities")
pwd = d[d.pwd]
stats("All PWD", pwd)
out("By type:")
counts(pwd["Disability type"], mask_small=True)

title("Sponsor-ready cohorts")
for name, mask in [
    ("First-generation, high need", (d.firstgen == True) & high),
    ("400-500 Level, high need", d.level.isin(["400 Level", "500 Level"]) & high),
    ("Female health, high need", health & d.female & high),
    ("Finance, First/2:1", (d.seg == "Accounting & Finance") & merit),
    ("100 Level, high need", (d.level == "100 Level") & high),
    ("STEM, First/2:1, high need", stem & merit & high),
    ("Medicine, First/2:1, high need", (d["sub"] == "Medicine & Surgery") & merit & high),
    ("Female STEM, First/2:1", stem & d.female & merit),
    ("Nursing, First/2:1, high need", (d["sub"] == "Nursing") & merit & high),
]:
    out(f"{name}: {int(mask.sum()):,}")

title("Family hardship")
out(f"Both parents reported deceased: {int(d.orph2.sum()):,}")
out(f"One parent reported deceased: {int(d.orph1.sum()):,}")
out(f"Lives with only mother or only father: {int(d.single.sum()):,}")

with open(OUT, "x", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"Saved {OUT}")

# Unmatched values go to a separate file: raw entries can contain names and phone numbers.
review = []
for label, raw, bad in [
    ("Field of study", "Field of study", d.seg == "Unclassified"),
    ("Institution", "Institution", d.itype == "Unclassified / foreign"),
    ("State of origin", "State of origin", d.so.isna() & d["State of origin"].notna()),
]:
    values = sorted({str(v)[:60] for v in d.loc[bad, raw]})
    review.append(f"{label} ({len(values)}):\n  " + ("\n  ".join(values) or "none"))
REVIEW = OUT.rsplit(".", 1)[0] + "_needs_review.txt"
with open(REVIEW, "x", encoding="utf-8") as f:
    f.write("INTERNAL ONLY - may contain personal data\n\n" + "\n\n".join(review) + "\n")
print(f"Saved {REVIEW}")