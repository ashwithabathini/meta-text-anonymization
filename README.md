# Tiny Meta Text Anonymization

A small, honest rebuild of the framework in Meta Engineering's post
[A Framework for Anonymizing Unstructured Data](https://engineering.fb.com/2026/12/16/security/a-framework-for-anonymizing-unstructured-data/)
(December 17, 2026). The post carries no individual byline; it credits
Meta's anonymization team in its acknowledgments.

Their idea, in my words: before free-form text can be used for model
training, personal details have to come out without destroying the useful
patterns. Meta does this in six steps: strip structured metadata, detect
potential identifiers, assess whether each one actually identifies someone,
replace the risky ones with synthetic data, measure how identifiable what
is left still is, and ring-fence the result so only certified data gets
used. The measurement step is the part I wanted to understand. They model a
"motivated intruder" who has the whole transformed dataset, uses a frontier
LLM to hunt for real personal information among the fakes, pays a cost to
verify each candidate, and gives up after a patience budget. The resulting
residual identifiability risk, RIDR, has to be at or below 1% before data
counts as anonymous.

Numbers Meta reported in their post (theirs, not reproduced here): their
PriNER detector covers 31 granular identifier types across 63 languages,
identifiers are remediated when a combination could narrow someone to 100
or fewer people, and the RIDR bar is 1% or less. Their sensitivity table
shows what that bar demands: at 50% prevalence of identifiable information,
detection recall has to reach about 98.36% to pass, and at 10% prevalence
about 92.52%. Their model assumes the intruder spots real and synthetic
identifiers with 75% accuracy each, tolerates one failed verification per
record (k=1), and abandons the dataset after wasting effort on 20% of it
(P=20%).

## What I built

A seeded simulation, standard library only. I generate 2,000 synthetic
free-text posts (seed 42) with planted identifiers, so I know the ground
truth exactly. 1,833 of the 2,000 records contain at least one planted
identifier, 7,417 planted identifier instances in total. Every person,
address, and number is invented; phone numbers use the reserved 555 range.
Each record also carries structured metadata (account ID, username, group
ID, timestamp) that step 1 strips.

The six steps, in miniature:

1. **Strip metadata.** The text travels alone; account and group fields
   never reach the later steps.
2. **Detect identifiers.** Regexes for emails, phones, dates of birth, and
   street addresses, context cues for names and employers, a city list, an
   age pattern, and a capitalized-bigram heuristic that catches some names
   and also fires on book titles and place names. That heuristic is where
   most false positives come from.
3. **Assess risk.** Direct identifiers (name, email, phone, address, date
   of birth) always get remediated. Indirect ones (age, city, employer,
   first name) are scored with a simple group-size model: each one divides
   an assumed base group, and the combination is remediated only if it
   narrows to 100 or fewer people, following Meta's rule of thumb. A lone
   age or city stays. Known public entities, like a public library, stay.
4. **Replace with synthetic data.** Same shape, invented values: a name
   becomes another name, a phone stays phone-shaped. The mapping back to
   the original is never stored, so there is nothing to reverse.
5. **Measure residual risk.** A RIDR-style estimate following the structure
   Meta describes, with their published assumptions (75% intruder accuracy
   on real and synthetic identifiers, k=1, P=20%). Their exact formula is
   shown as images in the post, so this is a transparent approximation of
   the described model, not their code.
6. **Ring-fence.** A dataset is admitted only if its residual risk clears
   the 1% bar. The manifest stores a hash and counts, no originals and no
   mapping.

Identifiers are planted in varied forms, because that is where detection
actually breaks: plain, lowercase name signatures, obfuscated emails
("priya dot sharma at example dot com"), spelled-out phone numbers, and a
small share of harder forms (partial name with initial, spaced-out email)
that no rule here catches. I run two configurations: a baseline single
detection pass, and a second sweep that adds patterns for the obfuscated,
spelled-out, and lowercase forms.

## Results

From `python run_experiment.py`, written to `results/summary.json`:

| | Baseline | Second sweep |
| --- | ---: | ---: |
| Detection precision | 98.3% | 98.4% |
| Detection recall | 94.4% | 98.8% |
| Remediation recall (identifiable instances) | 94.0% | 98.7% |
| Residual risk before anonymization | 81.9% | 81.9% |
| Residual risk after | 3.40% | 0.59% |
| Clears Meta's 1% bar | No | Yes |
| Topic keyword retention | 100% | 100% |
| Non-identifier token retention | 99.7% | 99.7% |

The baseline misses 418 planted identifiers: 163 lowercase names, 104
obfuscated emails, 62 spelled-out phones, and 89 of the harder forms. That
94.4% recall sounds decent and still leaves residual risk at 3.40%, more
than three times the bar, so the ring-fence refuses the dataset. This is
the same arithmetic as Meta's table: when identifiable information is
common, recall in the mid-90s is not enough.

The second sweep catches the obfuscated, spelled-out, and lowercase forms,
leaving only the 89 harder instances. Remediation recall reaches 98.7%,
residual risk falls to 0.59%, and the dataset is admitted. Utility barely
moves in either configuration: every topic keyword survives, and 99.7% of
non-identifier tokens are preserved verbatim, because replacement swaps
identifier-shaped spans instead of deleting sentences.

## Honest limits

- The detector is regexes and cues, not PriNER. Real text has far more
  identifier types, languages, and ambiguity than my templates, and a
  capitalized-bigram heuristic would not survive contact with it. The
  second sweep only looks good because I planted the forms it catches;
  the 89 harder instances it still misses are the more realistic signal.
- My prevalence is extreme by construction: 92% of records contain an
  identifier. That is why the recall bar bites so hard here. At lower
  prevalence the same detector would clear 1% more easily, exactly as
  Meta's table shows.
- The group-size model in step 3 is a toy with invented divisors. Meta
  uses LLMs to reason about group size in context; I use arithmetic.
- The RIDR estimate is my approximation of the model Meta describes, with
  their published assumptions. It is useful for comparing configurations,
  not a certification of anything.
- All data is synthetic and seeded. Nothing here touches real user text.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q
python run_experiment.py
```

10 tests cover metadata stripping, seeded generation, detection of direct
identifiers, the second sweep, risk assessment keeping lone indirect
details and public entities, replacement removing originals, RIDR falling
with recall, the ring-fence blocking high-risk data, and the experiment's
direction end to end.
