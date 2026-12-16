# SSM profile algorithm: PROD v TEST parity

Run: 2026-12-16 09:46:27 UTC

PROD = the Python service on `main` (`TRAITS`, `build_survey_results_from_db`, `TieBreaker` from main.py, run unchanged).
TEST = the TypeScript service on `staging` (`buildSurveyResultsFromDb`, `rankTraits`).
Both are given the same stored answers for every completed assessment, and all 12 strength ranks are compared.

| | |
|---|---|
| Completed assessments compared | **588** |
| Identical profile (all 12 ranks equal) | **588** |
| Different | **0** |
| With all 66 questions answered | 588 |
| Profiles with tied (shared) ranks, i.e. where the tie-breaker's deepest rules apply | 0 |

| Assessment type | Compared | Identical |
|---|---|---|
| participants | 132 | 132 |
| psychometrics | 451 | 451 |
| strength_profile | 5 | 5 |

Result: **every profile is identical.** The TEST service ranks every assessment exactly as PROD does.

## How to re-run

From `PDF-Generation`, with `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` set (read-only queries):

```bash
git fetch origin
git show origin/main:main.py > /tmp/prod_main.py
npx tsx scripts/parity/export-test-ranks.ts /tmp/export.json
python scripts/parity/compare_with_prod.py /tmp/prod_main.py /tmp/export.json docs/PARITY-PROD-V-TEST.md /tmp/details.csv
```

`details.csv` lists every assessment id with both top-3s; it holds no names or emails. As a check that the
comparison can fail, swapping two ranks in one exported profile is reported as 1 difference.

Input note: the question bank still names Initiative "Courage" on its option rows. TEST maps that name
(`src/scoring/fromAnswers.ts`); PROD's own trait list already says "Initiative", so the script gives PROD the
same mapping. Without it PROD would skip every Initiative question.
