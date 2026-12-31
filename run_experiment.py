"""Run the tiny anonymization experiment and write results/summary.json.

Two configurations on the same seeded records:
- baseline: one detection pass (regex + cues + capitalized-bigram heuristic)
- second sweep: baseline plus patterns for obfuscated emails, spelled-out
  phone numbers, and lowercase name signatures
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from anonymize import RingFence, generate_records, run_pipeline  # noqa: E402


def main():
    records = generate_records(n=2000, seed=42)
    results = {}
    for label, sweep in [("baseline", False), ("second_sweep", True)]:
        r = run_pipeline(records, second_sweep=sweep)
        fence = RingFence(threshold=0.01)
        admitted, reason = fence.admit(r.pop("_anonymized"),
                                       r["residual_risk_after"])
        r["ring_fence_admitted"] = admitted
        r["ring_fence_reason"] = reason
        results[label] = r
        print(f"\n== {label} ==")
        for key in ["detection_precision", "detection_recall",
                    "remediation_recall", "residual_risk_before",
                    "residual_risk_after", "keyword_retention",
                    "non_identifier_token_retention"]:
            print(f"  {key}: {r[key]:.4f}")
        print(f"  missed_by_form: {r['missed_by_form']}")
        print(f"  ring_fence: {reason}")

    os.makedirs("results", exist_ok=True)
    with open("results/summary.json", "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    print("\nwrote results/summary.json")


if __name__ == "__main__":
    main()
