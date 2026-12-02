# How Career Match and Role Fit work

For the ShawSight team. Updated 29 November 2026 (matches staging).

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

**If a candidate cannot finish:** the buyer emails support@shawsight.com and we send the report with those who have.
**If nobody agrees to share:** the buyer is emailed to say so, with no report.

**Stars and category** come from fixed cut-offs, so they never depend on who else was assessed:

| Fit Score | Stars | Job-Fit Category |
|---|---|---|
| above 58.5% | 5 | Very Strong Fit |
| above 48.6% | 4 | Strong Fit |
| above 40.0% | 3 | Satisfactory Fit |
| above 30.4% | 2 | Weak Fit |
| 30.4% or below | 1 | Very Weak Fit |

**Check:** for Chief Executives, the client's three sample candidates score 72.1%, 56.0% and 53.8% in both the workbook and the software.

---

## 3. The calculations

"Rank" is the person's place among the 12 strengths: 1 = strongest, 12 = least strong.

### Career Match

Career Match uses the same scoring and star cut-offs as Role Fit. Interests only remove occupations from the list.

| Step | What happens |
|---|---|
| 1. Interests | The 30 answers give six scores: Realistic, Investigative, Artistic, Social, Enterprising, Conventional. |
| 2. Interest filter | Each O*NET® occupation has its own six scores. Measure how closely the person's pattern follows it (-1 to 1). Remove occupations below 0. Nothing else is removed and no score changes. |
| 3. Score | Every remaining occupation is scored exactly as in the Role Fit table below: its 12 strengths are ranked, and the person is compared with that ranking. |
| 4. The list | Every occupation is given 1 to 5 stars. The report shows every occupation with 4 or 5 stars, best first, however many there are. 1 to 3 stars are not shown. |
| 5. Stars | From the Role Fit cut-off table in section 2: 1 to 5 stars. The same person and occupation always get the same stars. |

### Role Fit

| Step | What happens |
|---|---|
| 1. Rank the role | Put the role's 12 strengths in order, 1 = needed most. |
| 2. Shortfall | Candidate's rank minus the role's rank for each strength, or 0 if lower. Ranking a strength higher than the role needs costs nothing. |
| 3. Weight | The strengths the role needs most count most. |
| 4. Fit Score | 1 - (total weighted shortfall ÷ the worst possible total). 100% is a perfect match. |
| 5. Stars and category | Read from the cut-off table in section 2. |
| 6. Aligned | Up to 3 of the candidate's six strongest with no shortfall. |
| 7. Misaligned | Up to 3 of the candidate's six strongest with a shortfall, largest first. |
| 8. Report | Only candidates who said Yes, best score first. |

The exact worst-possible total is: for positions p = 1 to 11, add weight(p) × the larger of 0 or (13 - 2p).

---

## 4. Changing the report wording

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
