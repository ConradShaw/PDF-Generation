# Shaw Strengths Matrix® PDF Generator (JS / BullMQ)

Node + TypeScript service that scores assessments, renders HTML→PDF with Playwright,
uploads to Supabase Storage, and emails via Resend. Jobs are processed by **BullMQ**
workers backed by **Redis**.

## Endpoints

| Method | Path | Behaviour |
|--------|------|-----------|
| GET | `/health` | Health check |
| GET | `/admin/queues` | Bull Board UI (all PDF queues). Optional basic auth via `BULL_BOARD_USER` / `BULL_BOARD_PASSWORD` |
| POST | `/jobs/individual` | Enqueue individual report `{ "assessment_id": "..." }` → 202 |
| POST | `/jobs/team` | Enqueue team report `{ "company_id": "...", "force": false }` → 202 |
| POST | `/process-assessment` | Alias of `/jobs/individual` (SvelteKit compat) |
| POST | `/process-team-report` | Alias of `/jobs/team` (SvelteKit compat) |
| POST | `/jobs/career-match` | Enqueue the paid Career Match report `{ "purchase_id": "..." }` → 202 |
| POST | `/jobs/role-fit` | Enqueue the Role-Fit report `{ "company_id": "..." }` → 202. Re-queuing replaces the earlier report |

## Env

```
PORT=8080
REDIS_URL=redis://127.0.0.1:6379
SUPABASE_URL=...
SUPABASE_SERVICE_ROLE_KEY=...
RESEND_API_KEY=...
DISABLE_REPORT_EMAILS=false
RUN_WORKER=1
APP_URL=https://your-site   # used for the 'Unlock Career Matches' link in the free report email
BULL_BOARD_USER=admin       # optional; with PASSWORD, protects /admin/queues
BULL_BOARD_PASSWORD=...
ROLE_FIT_SHOW_FIT_SCORE=false  # true brings back the Fit Score column in the Role-Fit report (hidden since UAT 16 Dec 2026)
```

## Local

Put the settings above in a `.env` file in this folder: `npm run dev` and `npm start` read it automatically
(real environment variables always win, and production has no `.env`, so nothing changes there).
Redis must be running, and `REDIS_URL` must point at it.

```bash
npm install
npx playwright install chromium
# Redis must be running
npm run dev        # API + in-process workers, restarts on change
npm start          # API + in-process workers
# Open http://localhost:8080/admin/queues for Bull Board
# or
RUN_WORKER=0 npm start
npm run worker     # workers only
npm test
```

## Deploy

Docker image includes Playwright Chromium. Provide `REDIS_URL` (Railway Redis / Upstash)
plus Supabase and Resend secrets. Website `PDF_API_URL` should point at this service.

## Strength Profile (free) and Career Match (paid)

- **Free Strength Profile**: assessments of type `strength_profile` get a short report (12 ranked strengths,
  Work Archetype text for the #1 strength, unlock link) instead of the full individual report.
- **Psychometrics (research)**: type `psychometrics` is marked completed with no report and no email.
- **3 or more strengths tied for #1**: the website asks `POST /score/top-tie` before submitting and the participant picks one;
  every report ranks through `src/scoring/rankAssessment.ts`, which applies that pick.
- **Career Match**: `/jobs/career-match` takes the stored 66 answers plus the RIASEC result saved after payment
  (`career_match_purchases`): (1) the interest filter only removes occupations with a zero or negative interest
  correlation, (2) every remaining occupation is scored and starred with the Role Fit engine (`src/rolefit/engine.ts`:
  same formula, same fixed star cut-offs), then **every occupation with 4 or 5 stars** is listed (no minimum or maximum), about 40 to a page.
- Constants (minimum stars shown, star levels) live in `src/careers/constants.ts`; scoring constants live in `src/rolefit/engine.ts`.
- The strength formerly called Courage is now **Initiative**. Old question-database rows still say "Courage"; `src/scoring/fromAnswers.ts` maps them.

### Owner data (must be supplied before production)

| File | What | Status |
|------|------|--------|
| `data/archetypes.json` | The 12 Work Archetype texts | Drafted by Claude, approved by the owner 2026-11-19 (editable) |
| `data/ssm-mapping.json` | SSM strength → O*NET Work Style | Derived from the existing report copy; confirmed by the owner 2026-11-19 |
| `data/onet-occupations.json` | Generated from the public O*NET database | Regenerate with the script below |

With `NODE_ENV=production` (the Docker image) the free-profile and career jobs **refuse to run while a file is flagged
`"placeholder": true`**, so customers never receive placeholder text. Set the flag back to `true` to block sending again.

Regenerate occupations (download the CSV database from https://www.onetcenter.org/database.html):

```bash
npx tsx scripts/import-onet.ts <dir-with-csvs> 31.1
```

O*NET attribution (CC BY 4.0) is printed in the Career Match report; keep it.

## Role-Fit (team purchase against one O*NET occupation)

- **Trigger**: automatically when every invited candidate has finished, or by hand from the website's HR portal
  (`/hr/performance-ratings`, "Generate Role-Fit Report") at any time. Either way the report covers only candidates who
  **completed and agreed to share**; the email says "N of M invited candidates have completed" when not everyone has.
  If everyone finished but nobody agreed, the buyer gets a notice instead of a report.
- **Scoring** (`src/rolefit/engine.ts`, the client's workbook as corrected in UAT 14 and 17 Dec 2026):
  - the role's 12 strengths are ranked by O*NET demand; equal demand shares the average rank (3rd and 4th tied → 3.5),
    and **the average of those positions' weights too** (14.683% and 11.012% → both 12.848%; UAT 17 Dec 2026);
  - shortfall = max(0, candidate rank − role rank) × weight; the maximum gap per row is (13 − position) − role rank;
  - Fit Score = 1 − shortfall ÷ maximum; stars come from fixed cut-offs (`QUINTILE_CUTOFFS`: 30.353%, 40.002%, 48.617%, 58.508%), not from the other candidates.
- **Columns** (UAT 16 Dec 2026): Rank, Internal Candidates, Fit Rating (stars), Most Aligned Strength, Least Aligned Strength.
  Most Aligned = of all 12, the strength the role needs most with no shortfall (blank if every strength falls short; UAT 17 Dec
  2026, the polar opposite of Least Aligned). Least Aligned = the largest weighted shortfall across all 12 (blank if none). The Fit Score is still computed and
  still orders the candidates, but its column is off unless `ROLE_FIT_SHOW_FIT_SCORE=true`.
- **Career Match** scores every occupation with this same engine, so every Role-Fit scoring change applies to it too
  (`src/careers/matching.test.ts` checks the tie rule on Management Analysts).
- Plain-English write-up for the owner: `docs/HOW-CAREER-MATCH-AND-ROLE-FIT-WORK.md`.

## PROD v TEST parity of the SSM profile

`scripts/parity/` runs the Python service's ranking code from `main` (PROD) and this service's (TEST) on every completed
assessment in the database and compares all 12 ranks. Latest result and how to re-run: `docs/PARITY-PROD-V-TEST.md`.
