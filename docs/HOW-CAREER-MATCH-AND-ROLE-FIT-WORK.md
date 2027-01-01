# How Career Match and Role Fit work

For the ShawSight team. Updated 23 December 2026.

---

## 1. Career Match (A$49 per person)

One person finds out which occupations fit their strengths and interests.

| | Way A: from the website | Way B: after the free Strength Profile |
|---|---|---|
| 1 | Click **SSM® Career Matches** and pay A$49 | Take the free profile and open the unlock link in the email, then pay A$49 |
| 2 | Answer the 66 SSM® questions | (skipped: earlier answers are reused) |
| 3 | Answer 30 interest questions | Answer 30 interest questions |
| 4 | Report emailed as a PDF | Report emailed as a PDF |

Someone who pays and stops part-way can reopen their link and carry on where they left off.

**The report has:** the 12 Work Archetypes (strongest first), a career interests chart, every 4- and 5-star occupation as star ratings, about 40 to a page, and the O*NET® acknowledgement. Stars use the Role Fit cut-offs (section 2).

---

## 2. Role Fit (A$35 per candidate)

An organisation ranks candidates against a target role.

1. The buyer enters company, team, email, number of candidates (1 to 100) and the target role, then pays A$35 per candidate.
2. The buyer gets a confirmation page and a coupon code by email, and gives the code to each candidate.
3. Each candidate takes the assessment free with the coupon, then chooses whether to share their results.
4. When everyone has finished, the buyer is emailed one ranked report. **Only candidates who said Yes appear.**

**If a candidate cannot finish:** ShawSight opens the HR portal, loads the company code and clicks **Generate Role-Fit Report**. The report is sent with everyone who has completed and said Yes, and the email says how many of the invited candidates finished. It can be generated again later to include late finishers.
**If nobody agrees to share:** the buyer is emailed to say so, with no report.

**Stars** come from fixed cut-offs, so they never depend on who else was assessed:

| Fit Score | Stars |
|---|---|
| above 58.508% | 5 |
| above 48.617% to 58.508% | 4 |
| above 40.002% to 48.617% | 3 |
| above 30.353% to 40.002% | 2 |
| 30.353% or below | 1 |

These are the exact 20th, 40th, 60th and 80th percentile Fit Scores over every possible ranking of the 12 strengths. A score exactly on a cut-off takes the lower star rating.

**Check (UAT 17 Dec 2026):** Management Analysts has two pairs of tied strengths (3rd and 4th, 7th and 8th). Each pair shares the average rank (3.5, 7.5) and the average weight (12.848%, 4.065%). With that rule Fred scores 24.1% (1 star) and Jane 53.9% (4 stars), in Role Fit and Career Match alike.

---

## 3. The calculations

"Rank" is the person's place among the 12 strengths: 1 = strongest, 12 = least strong.

### Career Match

Career Match uses the same scoring and star cut-offs as Role Fit. Interests only remove occupations from the list.

**Tied strengths are handled identically.** Role Fit applies the averaged ranks and averaged weights to the one chosen occupation. Career Match applies the same averaged ranks and averaged weights to every occupation. Management Analysts, for example, has its 3rd and 4th strengths at rank 3.5 and 12.848% each, and its 7th and 8th at rank 7.5 and 4.065% each, in both reports.

**The ranks are stored, not recalculated.** Each of the 891 occupations is saved with its 1-12 ranks, ties included, in the occupation data file. Both reports read those stored ranks. They change only when a new O*NET® database is imported.

| Step | What happens |
|---|---|
| 1. Interests | The 30 answers give six scores: Realistic, Investigative, Artistic, Social, Enterprising, Conventional. |
| 2. Interest filter | Each O*NET® occupation has its own six scores. Measure how closely the person's pattern follows it (-1 to 1). Remove occupations below 0. Nothing else is removed and no score changes. |
| 3. Score | Every remaining occupation is scored exactly as in the Role Fit table below: its stored 1-12 ranks are read, tied strengths have the average rank and the average weight, and the person is compared with that ranking. |
| 4. The list | Every occupation is given 1 to 5 stars. The report shows every occupation with 4 or 5 stars, best first, however many there are. 1 to 3 stars are not shown. |
| 5. Stars | From the Role Fit cut-off table in section 2: 1 to 5 stars. The same person and occupation always get the same stars. |

### Role Fit

| Step | What happens |
|---|---|
| 1. Rank the role | Read the role's stored ranks for the 12 strengths, 1 = needed most. Strengths needed equally share the average rank (3rd and 4th tied: both 3.5). |
| 2. Shortfall | Candidate's rank minus the role's rank for each strength, or 0 if lower. Ranking a strength higher than the role needs costs nothing. |
| 3. Weight | The strengths the role needs most count most. If two or more strengths share the same average rank, their weights are averaged too (3rd 14.683% and 4th 11.012% tied: both 12.848%). |
| 4. Fit Score | 1 - (total weighted shortfall ÷ the worst possible total). 100% is a perfect match. It orders the candidates and sets the stars; since 16 Dec 2026 it is not printed in the report (it can be switched back on). |
| 5. Stars | Read from the cut-off table in section 2. |
| 6. Most Aligned Strength | Of the candidate's 12 strengths, the one the role needs most (ranked 1-12 for the role) with no shortfall. Blank if all 12 fall short. |
| 7. Least Aligned Strength | The strength with the largest weighted shortfall of all 12. Blank if nothing falls short. |
| 8. Report | Only candidates who said Yes, best score first. |

The exact worst-possible total is: for positions p = 1 to 11, add weight(p) × the larger of 0 or (13 - p - the role's rank at p). Without ties that is 13 - 2p; for a pair tied at 3.5 it is 6.5 and 5.5.

---

## Two rules that apply to people, not occupations

**3 or more of a person's own strengths tied for #1.** If the tie-breaker cannot separate them, the person is shown the tied strengths with their definitions and must choose one before the assessment is submitted. The choice becomes #1 and the Work Archetype. The tie-breaker then runs again on the other tied strengths only. No win total, strength-of-schedule score, or rank outside the tied group changes. Every report uses these same final ranks. (Research participants are not asked, because they receive no report.)

**Role Fit: agreeing to share.** Each candidate's decision is saved on their row of the Supabase `assessments` table: `share_report` (true or false) and `share_results_at` (when they decided). If someone changes their mind, edit both fields, then generate the report again from the HR portal. Reports already sent do not change.

---

## 4. Keeping the O*NET® data current

The occupation data is O*NET® 31.1 (December 2026). Every Monday an automatic check looks for a new O*NET® database release. When there is one, it imports the data, works out and stores the new ranks, runs the tests and opens a pull request on GitHub listing what changed. It goes live only when someone merges that request. The check uses O*NET's public database download, not the O*NET® API.

---

## 5. Changing the report wording

Wording is kept in simple text files, separate from the design, so a wording change never touches the layout.

| To change | Where the wording lives |
|---|---|
| Individual report | individual wording file |
| Team report | team wording file |
| Free Strength Profile (PDF and email) | profile wording file |
| Career Match report (PDF and email) | career wording file |
| Role Fit report and emails, star key, table headings, Fit Score text | Role Fit wording file |
| The 12 Work Archetype descriptions | archetypes file |
| Strengths to O*NET® work styles | mapping file |
| Website wording, including Role Fit consent text | website pages |
| Page design and layout | needs a developer |

**To make a change:** send the new wording to your developer, check it on the test site, then it goes live. New reports use it. Reports already sent do not change.

The legal wording and the star key are client-approved, so get the client's sign-off first.
