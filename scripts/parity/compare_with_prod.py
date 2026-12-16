"""
PROD v TEST parity, step 2 (PROD side). Runs the SSM profile algorithm exactly as the Python service on the
`main` branch (PROD) has it - TRAITS, build_survey_results_from_db and TieBreaker, taken verbatim from main.py -
on the answers exported by export-test-ranks.ts, and compares every strength's rank with the TypeScript (TEST)
result.

Usage (from PDF-Generation):
    git show origin/main:main.py > <tmp>/prod_main.py
    python scripts/parity/compare_with_prod.py <tmp>/prod_main.py <export.json> <report.md> [<details.csv>]

Only those three definitions are lifted out of main.py (with the standard-library imports they use), so the
PROD service's web, PDF and database dependencies are not needed.

The one input difference: the question bank still names Initiative "Courage" on its option rows, which the
TEST service maps (src/scoring/fromAnswers.ts). PROD's TRAITS already says "Initiative", so PROD is given the
same mapping; without it PROD would drop every Initiative question.
"""
import ast, csv, itertools, json, sys
from statistics import mean
from typing import Dict, List, Tuple

main_path, export_path, report_path = sys.argv[1:4]
details_path = sys.argv[4] if len(sys.argv) > 4 else None

source = open(main_path, encoding="utf-8").read()
tree = ast.parse(source)
wanted = {"TRAITS", "build_survey_results_from_db", "TieBreaker"}
picked = []
for node in tree.body:
    name = getattr(node, "name", None)
    if name is None and isinstance(node, ast.Assign):
        name = next((t.id for t in node.targets if isinstance(t, ast.Name)), None)
    if name in wanted:
        picked.append(ast.get_source_segment(source, node))
        wanted.discard(name)
if wanted:
    raise SystemExit(f"main.py is missing {sorted(wanted)}")
prod = {"itertools": itertools, "mean": mean, "Dict": Dict, "List": List, "Tuple": Tuple}
exec("\n\n".join(picked), prod)

data = json.load(open(export_path, encoding="utf-8"))
LEGACY = {"Courage": "Initiative"}
options = [dict(o, construct=LEGACY.get(o["construct"].strip().title(), o["construct"])) for o in data["options"]]
questions = data["questions"]

rows, mismatches = [], []
for rec in data["assessments"]:
    results = prod["build_survey_results_from_db"](rec["answers"], questions, options)
    ordered, ranks = prod["TieBreaker"](prod["TRAITS"], results).rank_with_average_ranks()
    test_ranks = rec["test"]["ranks"]
    diff = [t for t in prod["TRAITS"] if float(ranks[t]) != float(test_ranks[t])]
    rows.append({"assessment_id": rec["id"], "type": rec["type"], "created_at": rec["created_at"][:10], "answers": rec["answered"],
                 "match": "yes" if not diff else "NO", "prod_top3": ", ".join(ordered[:3]), "test_top3": ", ".join(rec["test"]["ordered"][:3]),
                 "differing": "; ".join(f"{t} PROD {ranks[t]} / TEST {test_ranks[t]}" for t in diff)})
    if diff:
        mismatches.append(rows[-1])

n, ok = len(rows), len(rows) - len(mismatches)
tied = sum(1 for rec in data["assessments"] if any(float(r) % 1 for r in rec["test"]["ranks"].values()))
full = sum(1 for r in rows if r["answers"] == len(questions))
by_type = {}
for r in rows:
    by_type.setdefault(r["type"], [0, 0])
    by_type[r["type"]][0] += 1
    by_type[r["type"]][1] += r["match"] == "yes"

lines = [
    "# SSM profile algorithm: PROD v TEST parity",
    "",
    f"Run: {data['exported_at'][:19].replace('T', ' ')} UTC",
    "",
    "PROD = the Python service on `main` (`TRAITS`, `build_survey_results_from_db`, `TieBreaker` from main.py, run unchanged).",
    "TEST = the TypeScript service on `staging` (`buildSurveyResultsFromDb`, `rankTraits`).",
    "Both are given the same stored answers for every completed assessment, and all 12 strength ranks are compared.",
    "",
    "| | |",
    "|---|---|",
    f"| Completed assessments compared | **{n}** |",
    f"| Identical profile (all 12 ranks equal) | **{ok}** |",
    f"| Different | **{n - ok}** |",
    f"| With all {len(questions)} questions answered | {full} |",
    f"| Profiles with tied (shared) ranks, i.e. where the tie-breaker's deepest rules apply | {tied} |",
    "",
    "| Assessment type | Compared | Identical |",
    "|---|---|---|",
    *[f"| {t} | {c} | {m} |" for t, (c, m) in sorted(by_type.items())],
    "",
]
if mismatches:
    lines += ["## Differences", "", "| Assessment | Strengths that differ |", "|---|---|"]
    lines += [f"| {r['assessment_id']} | {r['differing']} |" for r in mismatches]
else:
    lines += ["Result: **every profile is identical.** The TEST service ranks every assessment exactly as PROD does."]
open(report_path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
if details_path:
    with open(details_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
print(f"{ok}/{n} identical, {n - ok} different")
