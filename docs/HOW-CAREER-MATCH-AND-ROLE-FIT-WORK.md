# How Career Match and Role Fit work, and how to edit report text

Written for: the client's team (Conrad) and anyone who maintains the reports. No coding needed for Part 3.

---

## 1. Career Match (paid, A$49 per person)

**Who:** one person, after they finish the free SSM Strength Profile.

**Flow**
1. The person answers the 66 SSM questions (free) and gets the short Strength Profile by email.
2. They follow the unlock link in that email and pay in Stripe (price lookup key `career_match_unlock`).
3. After payment they answer the 30 O*NET Mini Interest Profiler questions. The 66 SSM questions are **never asked again**; their saved answers are reused.
4. A PDF with their ranked Career Matches is emailed.

**How the matches are chosen** (code: `src/careers/matching.ts`, settings: `src/careers/constants.ts`)

| Step | What happens |
|---|---|
| 1. Interests | The 30 answers give six Holland interest scores (R, I, A, S, E, C). |
| 2. Interest shortlist | Each O*NET occupation also has six interest scores. The person's six scores are compared with the occupation's six (a correlation from -1 to 1). Only occupations with a positive match are kept, best first, at most **150**. |
| 3. Strengths score | For each shortlisted occupation, the 12 SSM strengths are mapped to O*NET Work Styles (`data/ssm-mapping.json`). The occupation's twelve values are rescaled to 0-100 within that occupation. The person's strengths are turned into levels from rank 1 = 100 down to rank 12 = 0. The closer the two are, the higher the score. The person's top-ranked strengths count most: each step down the ranking counts 80% of the one above. |
| 4. Top 25 | The 25 best scores are shown, best first. |
| 5. Stars | The 25 are split into five equal groups: best 5 = 5 stars, next 5 = 4 stars ... last 5 = 1 star. Equal scores always get the same stars. Percentages are never shown. |

The report also shows all 12 Work Archetype texts (`data/archetypes.json`) and the O*NET attribution.

**Where the numbers can be changed:** `src/careers/constants.ts` (the 0.8 ratio, the 150 shortlist, the 25 list, 5 star levels). The strength-to-Work-Style mapping is `data/ssm-mapping.json`.

---

## 2. Role Fit (paid, per candidate, bought by an organisation)

**Who:** an organisation that wants to rank candidates against a target role.

**Flow**
1. The buyer opens `/role-fit`, enters company, team name, email, number of candidates (2-100) and chooses the target role from the O*NET occupation list. They pay **price per candidate x number of candidates** (Stripe lookup key `role_fit_assessment`).
2. We give the buyer a coupon. Each candidate takes the SSM assessment with the coupon.
3. At the end each candidate chooses whether to share their results with the buyer. Only candidates who say **Yes** appear in the report.
4. When all candidates have finished, one ranked Role Fit PDF is emailed to the buyer.

**How candidates are scored** (code: `src/rolefit/engine.ts`; follows the client's workbook "Role mapping v0 5 FULL CALC")

1. The target role's 12 mapped Work Style values are ranked 1 (highest) to 12. Equal values share the average of the positions they occupy.
2. The weights for role positions 1 to 11 are 26.102%, 19.577%, 14.683%, 11.012%, 8.259%, 6.194%, 4.646%, 3.484%, 2.613%, 1.960%, 1.470% (each is 0.75 times the one before; they add to 100%). Position 12 has weight 0.
3. For each strength: **shortfall = how much worse the candidate ranks it than the role does** (never negative; ranking a strength better than the role costs nothing).
4. Weighted shortfall = sum of (weight x shortfall).
5. **Fit Score = 1 - (weighted shortfall / the largest weighted shortfall possible)**, shown as a percentage. The largest possible gap for position p is 13 - 2p.
6. **Stars and Job-Fit Category** come from fixed cut-offs, so a candidate's stars never depend on the other candidates:

| Fit Score | Stars | Job-Fit Category |
|---|---|---|
| above 58.508% | 5 | Very Strong Fit |
| above 48.617% | 4 | Strong Fit |
| above 40.002% | 3 | Satisfactory Fit |
| above 30.353% | 2 | Weak Fit |
| 30.353% or below | 1 | Very Weak Fit |

7. **Aligned strengths** are taken from the candidate's top six: strengths with no shortfall (up to 3, in the role's order). **Misaligned** are top-six strengths with a shortfall, largest weighted shortfall first (up to 3).

Check: for Chief Executives the client's three sample candidates score 72.1%, 56.0% and 53.8% in both the workbook and the software.

---

## 3. Pseudocode

**Career Match**

1. user = the person's six interest scores (R, I, A, S, E, C) from the 30 questions
2. for each O*NET occupation: fit = correlation(user, occupation's six interest scores)
3. shortlist = occupations with fit above 0, best fit first, at most 150
4. for each occupation in shortlist:
   - required[strength] = the occupation's value for that strength, rescaled to 0-100 within the occupation
   - level[strength] = 100 x (12 - rank) / 11 (rank 1 = 100, rank 12 = 0)
   - weight[strength] = 0.8 to the power (rank - 1)
   - closeness[strength] = 1 - |level - required| / 100
   - score = sum(weight x closeness) / sum(weight) x 100
5. final = the 25 highest scores, best first
6. stars = 5 minus floor(position x 5 / 25), where equal scores share the stars of the first of them

**Role Fit**

1. roleRank = rank the role's 12 mapped values (1 = highest; ties share the average position)
2. for each strength s:
   - shortfall[s] = max(0, candidateRank[s] - roleRank[s])
   - weighted[s] = weight(position of s in the role) x shortfall[s]
3. score = 1 - sum(weighted) / sum(weight(p) x max(0, 13 - 2p) for p = 1 to 11)
4. stars and Job-Fit Category = the first row of the cut-off table that the score exceeds
5. aligned = up to 3 of the candidate's top six with shortfall 0, in the role's order
6. misaligned = up to 3 of the candidate's top six with shortfall above 0, largest weighted shortfall first
7. report = candidates who answered Yes to sharing, ranked by score, best first

---

## 4. How to edit report text (PDF and email)

All report wording is in plain text files; the layout is in separate files, so wording changes never touch the layout.

| What you want to change | File (repo PDF-Generation) |
|---|---|
| Individual report wording | `src/copy/individual.json` |
| Team report wording | `src/copy/team.json` |
| Free Strength Profile (PDF and email) | `src/copy/profile.json` |
| Career Match report (PDF and email) | `src/copy/career.json` |
| Role Fit report (PDF and email), including the star legend, table headings and the Fit Score text | `src/copy/roleFit.json` |
| The 12 Work Archetype texts | `data/archetypes.json` |
| Strength to O*NET Work Style mapping | `data/ssm-mapping.json` |
| Page layout and design | `src/templates/*.ts` (needs a developer) |

Email subjects and bodies are the `email` section of each of those files.

Website wording (buttons, pages, the Role Fit consent text) is in the MVP-Website repo under `src/routes/...` (consent text: `src/lib/components/RoleFitConsent.svelte`).

**Steps for a wording change**
1. Edit the text inside the quotation marks of the right `.json` file. Do not delete quotation marks, commas or `{...}` placeholders such as a company name.
2. Save it on a new branch and open a pull request into `staging`.
3. A developer runs the automated tests (`npm test`). They check the reports still render with the expected sections; some tests quote wording, so one may need updating to match a deliberate wording change.
4. After the change is merged, the hosting platform redeploys the PDF service. New reports use the new wording; reports already sent do not change.
5. Preview by running the service locally (see README) or by completing a test purchase on staging and opening the emailed PDF.

Legal texts (the `legal` fields) and the star legend are client-approved wording: please keep sign-off from the client before changing them.
