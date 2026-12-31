"""Tiny rebuild of Meta's unstructured-data anonymization framework.

Seeded synthetic free-text records with planted identifiers, then the six
steps from Meta Engineering's Dec 17, 2026 post, in miniature:

1. Remove structured metadata
2. Detect potential identifiers
3. Identifiability risk assessment (remediate if a combination could
   narrow someone to 100 or fewer people; direct identifiers always)
4. Remove or replace identifiable information (synthetic replacement,
   mapping never stored)
5. Measure residual identifiability (a RIDR-style motivated-intruder
   estimate, using Meta's published assumptions)
6. Ring-fence the anonymized data (admit only if residual risk <= 1%)

Standard library only. All people, addresses, and numbers here are invented.
Phone numbers use the reserved 555 range.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Synthetic record generation (planted identifiers = ground truth)
# --------------------------------------------------------------------------

FIRST = ["Priya", "Marcus", "Elena", "David", "Fatima", "John", "Aisha",
         "Carlos", "Mei", "Tom", "Sarah", "James", "Nadia", "Peter",
         "Lucia", "Omar", "Grace", "Henry", "Ingrid", "Sam"]
LAST = ["Sharma", "Johnson", "Petrova", "Kim", "Haddad", "Smith", "Bello",
        "Garcia", "Chen", "Brown", "Lee", "Wilson", "Ali", "Novak",
        "Rossi", "Hassan", "Okafor", "Taylor", "Larsen", "Patel"]
CITIES = ["Houston", "Austin", "Memphis", "Denver", "Chicago", "Seattle",
          "Portland", "Atlanta", "Phoenix", "Dallas"]
EMPLOYERS = ["Acme Logistics", "Northwind Traders", "Blue Peak Health",
             "Summit Foods", "Harbor Freight Lines", "Cedar Point Labs",
             "Metro Transit Authority", "Lakeside Schools"]
STREETS = ["Elm Avenue", "Oak Street", "Maple Drive", "Cedar Lane",
           "River Road", "Hillcrest Boulevard"]
TOPICS = [
    ("car", "my car makes a rattling noise when I brake",
     ["car", "rattling", "brake"]),
    ("gift", "looking for a birthday gift for my sister who loves gardening",
     ["birthday", "gift", "gardening"]),
    ("cooking", "how long do I bake sourdough bread at home",
     ["bake", "sourdough", "bread"]),
    ("travel", "best cheap flights and hotels for a weekend trip",
     ["flights", "hotels", "weekend"]),
    ("garden", "my tomato plants keep getting yellow leaves",
     ["tomato", "plants", "leaves"]),
    ("job", "tips for negotiating a salary offer without burning bridges",
     ["salary", "offer", "negotiating"]),
]
PUBLIC_ENTITIES = ["Houston Public Library", "Central Community Center",
                   "Riverside Tennis Club"]
DISTRACTORS = ["I read Atomic Habits last week",
               "we flew through Paris Charles de Gaulle airport",
               "the New York Times wrote about this"]


@dataclass
class Span:
    start: int
    end: int
    kind: str          # name, email, phone, age, city, employer, address, dob,
                       # first_name, public
    text: str
    form: str = "plain"  # plain | lowercase | obfuscated | spelled


@dataclass
class Record:
    text: str
    metadata: dict
    planted: list = field(default_factory=list)   # list[Span] ground truth
    keywords: list = field(default_factory=list)


def _assemble(parts):
    """parts: list of (text, kind_or_None, form). Returns text + spans."""
    text, spans, pos = "", [], 0
    for chunk, kind, form in parts:
        if kind:
            spans.append(Span(pos, pos + len(chunk), kind, chunk, form))
        text += chunk
        pos += len(chunk)
    return text, spans


def generate_records(n=2000, seed=42):
    rng = random.Random(seed)
    records = []
    for i in range(n):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        city, employer = rng.choice(CITIES), rng.choice(EMPLOYERS)
        age = rng.randint(19, 72)
        topic, body, keywords = rng.choice(TOPICS)
        parts = []
        roll = rng.random()

        if roll < 0.08:
            # No personal identifiers at all, sometimes a public entity.
            parts.append((body.capitalize() + ". ", None, "plain"))
            if rng.random() < 0.5:
                parts += [("We meet at the ", None, "plain"),
                          (rng.choice(PUBLIC_ENTITIES), "public", "plain"),
                          (" on Saturdays.", None, "plain")]
            elif rng.random() < 0.5:
                parts.append((rng.choice(DISTRACTORS) + ".", None, "plain"))
        elif roll < 0.16:
            # Single indirect identifier only: should survive risk review.
            choice = rng.choice(["age", "city", "first_name"])
            if choice == "age":
                parts += [(f"I am {age} years old and ", None, "plain")]
                # rebuild so the age itself is the planted span
                parts = [("I am ", None, "plain"),
                         (f"{age} years old", "age", "plain"),
                         (f" and {body}.", None, "plain")]
            elif choice == "city":
                parts = [("Hello from ", None, "plain"),
                         (city, "city", "plain"),
                         (f". {body.capitalize()}.", None, "plain")]
            else:
                parts = [(body.capitalize() + ". Thanks, ", None, "plain"),
                         (first, "first_name", "plain"),
                         (".", None, "plain")]
        else:
            # A mix of direct + indirect identifiers, in varied forms.
            form = rng.choices(
                ["plain", "lowercase", "obfuscated", "spelled", "tricky"],
                weights=[0.69, 0.10, 0.10, 0.08, 0.03])[0]
            name = f"{first} {last}"
            if form == "tricky":
                # Partial name with initial: no detector rule catches it.
                parts += [("Hi, this is ", None, "plain"),
                          (f"{first} {last[0]}.", "name", "tricky"),
                          (f" and {body}. ", None, "plain")]
            elif form == "lowercase":
                parts += [(body.capitalize() + ". ", None, "plain"),
                          (name.lower(), "name", "lowercase"),
                          (" here. ", None, "plain")]
            else:
                parts += [("Hi, my name is ", None, "plain"),
                          (name, "name", "plain"),
                          (f" and {body}. ", None, "plain")]
            if rng.random() < 0.75:
                local = f"{first.lower()}.{last.lower()}"
                if form == "tricky":
                    email = (f"{first.lower()} . {last.lower()} "
                             f"@ example . com")
                    parts += [("Reach me at ", None, "plain"),
                              (email, "email", "tricky"),
                              (". ", None, "plain")]
                elif form == "obfuscated":
                    email = (f"{first.lower()} dot {last.lower()} "
                             f"at example dot com")
                    parts += [("Reach me at ", None, "plain"),
                              (email, "email", "obfuscated"),
                              (". ", None, "plain")]
                else:
                    parts += [("Reach me at ", None, "plain"),
                              (f"{local}@example.com", "email", "plain"),
                              (". ", None, "plain")]
            if rng.random() < 0.6:
                digits = f"555-01{rng.randint(10, 99)}"
                if form == "spelled":
                    words = {"0": "zero", "1": "one", "2": "two", "3": "three",
                             "4": "four", "5": "five", "6": "six",
                             "7": "seven", "8": "eight", "9": "nine"}
                    area = rng.choice(["713", "901", "312"])
                    spelled = " ".join(words[d] for d in area + "5550142")
                    parts += [("Call me on ", None, "plain"),
                              (spelled, "phone", "spelled"),
                              (". ", None, "plain")]
                else:
                    area = rng.choice(["713", "901", "312", "206"])
                    parts += [("Call me on ", None, "plain"),
                              (f"({area}) {digits}", "phone", "plain"),
                              (". ", None, "plain")]
            if rng.random() < 0.55:
                parts += [("I live in ", None, "plain"),
                          (city, "city", "plain"),
                          (" and I am ", None, "plain"),
                          (f"{age} years old", "age", "plain"),
                          (". ", None, "plain")]
            if rng.random() < 0.45:
                parts += [("I work at ", None, "plain"),
                          (employer, "employer", "plain"),
                          (". ", None, "plain")]
            if rng.random() < 0.3:
                addr = f"{rng.randint(100, 9899)} {rng.choice(STREETS)}"
                parts += [("My address is ", None, "plain"),
                          (addr, "address", "plain"),
                          (". ", None, "plain")]
            if rng.random() < 0.25:
                dob = (f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/"
                       f"{rng.randint(1955, 2005)}")
                parts += [("I was born on ", None, "plain"),
                          (dob, "dob", "plain"),
                          (". ", None, "plain")]

        text, spans = _assemble(parts)
        metadata = {
            "account_id": f"acct-{100000 + i}",
            "username": f"{first.lower()}.{last.lower()}{i}",
            "group_id": f"group-{rng.randint(1, 50)}",
            "posted_at": f"2026-12-{rng.randint(1, 28):02d}T10:00:00Z",
        }
        records.append(Record(text=text.strip(), metadata=metadata,
                              planted=spans, keywords=list(keywords)))
    return records


# --------------------------------------------------------------------------
# Step 1: remove structured metadata
# --------------------------------------------------------------------------

def strip_metadata(record):
    """Return the text alone; metadata never travels with it."""
    return record.text


# --------------------------------------------------------------------------
# Step 2: detect potential identifiers
# --------------------------------------------------------------------------

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"\(\d{3}\)\s*555-01\d{2}|\b\d{3}[-. ]555[-. ]01\d{2}\b")
DOB_RE = re.compile(r"\b\d{2}/\d{2}/\d{4}\b")
ADDRESS_RE = re.compile(
    r"\b\d{3,4}\s+(?:[A-Z][a-z]+\s+)?"
    r"(?:Avenue|Street|Drive|Lane|Road|Boulevard)\b")
AGE_RE = re.compile(r"\b\d{1,2} years old\b")
NAME_CUE_RE = re.compile(
    r"(?:my name is|i am|i'm|this is)\s+([A-Z][a-z]+ [A-Z][a-z]+)",
    re.IGNORECASE)
EMPLOYER_RE = re.compile(
    r"work at ([A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+){1,3})")
CITY_RE = re.compile(
    r"(?:live in|from|near|in) (" + "|".join(CITIES) + r")\b")
FIRST_NAME_RE = re.compile(r"Thanks, ([A-Z][a-z]+)\.")
CAP_BIGRAM_RE = re.compile(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b")

# Second-sweep patterns for the forms a plain regex pass misses.
OBFUSCATED_EMAIL_RE = re.compile(
    r"\b[a-z]+ dot [a-z]+ at [a-z]+ dot com\b")
SPELLED_PHONE_RE = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine)"
    r"(?: (?:zero|one|two|three|four|five|six|seven|eight|nine)){9}\b")
LOWERCASE_NAME_RE = re.compile(
    r"(?:^|\. )([a-z]+ [a-z]+) here\.")


def _add(found, text, kind, start, end):
    if any(not (end <= s.start or start >= s.end) for s in found):
        return  # overlaps an existing detection; first rule wins
    found.append(Span(start, end, kind, text[start:end]))


def detect(text, second_sweep=False):
    found = []
    for m in EMAIL_RE.finditer(text):
        _add(found, text, "email", m.start(), m.end())
    for m in PHONE_RE.finditer(text):
        _add(found, text, "phone", m.start(), m.end())
    for m in DOB_RE.finditer(text):
        _add(found, text, "dob", m.start(), m.end())
    for m in ADDRESS_RE.finditer(text):
        _add(found, text, "address", m.start(), m.end())
    for m in NAME_CUE_RE.finditer(text):
        _add(found, text, "name", m.start(1), m.end(1))
    for m in EMPLOYER_RE.finditer(text):
        _add(found, text, "employer", m.start(1), m.end(1))
    for m in AGE_RE.finditer(text):
        _add(found, text, "age", m.start(), m.end())
    for m in CITY_RE.finditer(text):
        _add(found, text, "city", m.start(1), m.end(1))
    for m in FIRST_NAME_RE.finditer(text):
        _add(found, text, "first_name", m.start(1), m.end(1))
    # Capitalized-bigram heuristic: catches names/public entities the cues
    # missed, at the cost of false positives on titles and place names.
    for m in CAP_BIGRAM_RE.finditer(text):
        if m.start() == 0:
            continue  # sentence-initial capitalization is not a signal
        _add(found, text, "name", m.start(1), m.end(1))
    if second_sweep:
        for m in OBFUSCATED_EMAIL_RE.finditer(text):
            _add(found, text, "email", m.start(), m.end())
        for m in SPELLED_PHONE_RE.finditer(text):
            _add(found, text, "phone", m.start(), m.end())
        for m in LOWERCASE_NAME_RE.finditer(text):
            _add(found, text, "name", m.start(1), m.end(1))
    return sorted(found, key=lambda s: s.start)


# --------------------------------------------------------------------------
# Step 3: identifiability risk assessment
# --------------------------------------------------------------------------

DIRECT = {"name", "email", "phone", "address", "dob"}
INDIRECT = {"age", "city", "employer", "first_name"}
# Rough group-size model: a lone indirect detail leaves a huge group;
# each extra indirect detail divides it. Direct identifiers identify alone.
BASE_GROUP = 2_000_000
DIVISORS = {"city": 40, "age": 60, "employer": 500, "first_name": 50}
GROUP_THRESHOLD = 100  # Meta's rule of thumb: remediate at 100 or fewer


def assess_risk(detected):
    """Split detections into (remediate, keep).

    Public information stays. Direct identifiers always go. Indirect
    identifiers go only when their combination narrows the group to
    GROUP_THRESHOLD or fewer. If a direct identifier is present, indirect
    ones go too, since together they describe one person.
    """
    public = [s for s in detected if s.kind == "name"
              and any(s.text in p for p in PUBLIC_ENTITIES)]
    rest = [s for s in detected if s not in public]
    direct = [s for s in rest if s.kind in DIRECT]
    indirect = [s for s in rest if s.kind in INDIRECT]
    group = BASE_GROUP
    for s in indirect:
        group /= DIVISORS[s.kind]
    if direct or group <= GROUP_THRESHOLD:
        return direct + indirect, public
    return [], public + indirect


# --------------------------------------------------------------------------
# Step 4: synthetic replacement (mapping is never stored)
# --------------------------------------------------------------------------

FAKE_FIRST = ["Alex", "Jordan", "Taylor", "Robin", "Casey", "Jamie",
              "Morgan", "Riley"]
FAKE_LAST = ["Walker", "Brooks", "Reed", "Cole", "Barnes", "Frost",
             "Lane", "West"]
FAKE_EMPLOYERS = ["Generic Industries", "Sample Company", "Example Group",
                  "Placeholder Partners"]


def _replacement(span, rng):
    if span.kind == "name":
        return f"{rng.choice(FAKE_FIRST)} {rng.choice(FAKE_LAST)}"
    if span.kind == "first_name":
        return rng.choice(FAKE_FIRST)
    if span.kind == "email":
        return (f"{rng.choice(FAKE_FIRST).lower()}."
                f"{rng.choice(FAKE_LAST).lower()}@example.org")
    if span.kind == "phone":
        return f"(555) 555-01{rng.randint(10, 99)}"
    if span.kind == "age":
        return f"{rng.randint(20, 70)} years old"
    if span.kind == "city":
        return rng.choice([c for c in CITIES if c != span.text])
    if span.kind == "employer":
        return rng.choice(FAKE_EMPLOYERS)
    if span.kind == "address":
        return f"{rng.randint(100, 9899)} {rng.choice(STREETS)}"
    if span.kind == "dob":
        return (f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/"
                f"{rng.randint(1955, 2005)}")
    return "[removed]"


def replace(text, spans, rng):
    out, pos = "", 0
    for s in sorted(spans, key=lambda x: x.start):
        out += text[pos:s.start] + _replacement(s, rng)
        pos = s.end
    return out + text[pos:]


# --------------------------------------------------------------------------
# Step 5: residual identifiability (RIDR-style estimate)
# --------------------------------------------------------------------------

def ridr(per_record, a_real=0.75, a_synth=0.75, patience=0.20, k=1):
    """per_record: list of (n_real, n_synth) identifiable-instance counts.

    Follows the structure Meta published: an intruder picks records at
    random, judges each candidate real or fake (correctly spotting real
    ones at rate a_real and fakes at a_synth), verifies what they judge
    real, tolerates k failed verifications per record, and abandons the
    dataset after wasting effort on `patience` of it. RIDR is the share
    of the dataset they would identify before giving up.

    Meta's exact formula is shown as images in the post, so this is a
    transparent approximation of the described model, not their code.
    """
    if k != 1:
        raise ValueError("this tiny version models k=1 only")
    extractable, burn = [], []
    for n_real, n_synth in per_record:
        # P(at least one candidate judged real)
        p_no_attempt = (1 - a_real) ** n_real * a_synth ** n_synth
        p_attempt = 1 - p_no_attempt
        judged_real = a_real * n_real + (1 - a_synth) * n_synth
        p_yield = (a_real * n_real / judged_real) if judged_real else 0.0
        extractable.append(p_attempt * p_yield)
        burn.append(p_attempt * (1 - p_yield))
    avg_extract = sum(extractable) / len(extractable)
    avg_burn = sum(burn) / len(burn)
    scanned = 1.0 if avg_burn == 0 else min(1.0, patience / avg_burn)
    return avg_extract * scanned


# --------------------------------------------------------------------------
# Step 6: ring-fence
# --------------------------------------------------------------------------

class RingFence:
    """Admits a transformed dataset only if it clears the risk bar and
    carries no structured metadata. Stores a hash and counts, never the
    original-to-replacement mapping (there is none to store)."""

    def __init__(self, threshold=0.01):
        self.threshold = threshold
        self.manifest = None

    def admit(self, texts, residual_risk):
        if residual_risk > self.threshold:
            return False, (f"residual risk {residual_risk:.4%} exceeds "
                           f"{self.threshold:.0%} bar; not admitted")
        blob = "\n".join(texts).encode()
        self.manifest = {
            "records": len(texts),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "residual_risk": residual_risk,
            "threshold": self.threshold,
            "metadata_fields_present": 0,
            "mapping_stored": False,
        }
        return True, "admitted"

    def manifest_json(self):
        return json.dumps(self.manifest, indent=2, sort_keys=True)


# --------------------------------------------------------------------------
# Full pipeline + scoring against planted ground truth
# --------------------------------------------------------------------------

def _overlaps(a, b):
    return not (a.end <= b.start or b.end <= a.start)


def run_pipeline(records, second_sweep=False, seed=7):
    rng = random.Random(seed)
    anonymized, per_record_before, per_record_after = [], [], []
    tp = fp = fn = 0
    remediated = identifiable_total = 0
    keyword_hits = keyword_total = 0
    token_kept = token_total = 0
    missed_forms = {}

    for rec in records:
        text = strip_metadata(rec)                       # step 1
        detected = detect(text, second_sweep)            # step 2
        to_fix, _kept = assess_risk(detected)            # step 3
        out = replace(text, to_fix, rng)                 # step 4
        anonymized.append(out)

        planted = [s for s in rec.planted if s.kind != "public"]
        # Which planted identifiers are identifiable in context? Direct
        # ones always; indirect ones when combined with anything else.
        kinds = {s.kind for s in planted}
        has_direct = bool(kinds & DIRECT)
        identifiable = [s for s in planted
                        if s.kind in DIRECT or has_direct
                        or len([p for p in planted
                                if p.kind in INDIRECT]) >= 2]
        identifiable_total += len(identifiable)

        for s in detected:
            if any(_overlaps(s, p) for p in planted):
                tp += 1
            else:
                fp += 1
        for p in planted:
            if not any(_overlaps(p, s) for s in detected):
                fn += 1
                missed_forms[p.form] = missed_forms.get(p.form, 0) + 1

        fixed = [p for p in identifiable
                 if any(_overlaps(p, s) for s in to_fix)]
        remediated += len(fixed)
        per_record_before.append((len(identifiable), 0))
        per_record_after.append((len(identifiable) - len(fixed),
                                 len(fixed)))

        for kw in rec.keywords:
            keyword_total += 1
            keyword_hits += kw.lower() in out.lower()
        # Utility: non-identifier tokens preserved verbatim.
        masked = text
        for p in sorted(planted, key=lambda x: -x.start):
            masked = masked[:p.start] + " " + masked[p.end:]
        for tok in re.findall(r"[A-Za-z]{3,}", masked):
            token_total += 1
            token_kept += tok in out

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "records": len(records),
        "detection_precision": precision,
        "detection_recall": recall,
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "missed_by_form": missed_forms,
        "identifiable_instances": identifiable_total,
        "remediated_instances": remediated,
        "remediation_recall": (remediated / identifiable_total
                               if identifiable_total else 0.0),
        "residual_risk_before": ridr(per_record_before),
        "residual_risk_after": ridr(per_record_after),
        "keyword_retention": keyword_hits / keyword_total,
        "non_identifier_token_retention": token_kept / token_total,
        "anonymized_sample": anonymized[:3],
        "_anonymized": anonymized,
    }
