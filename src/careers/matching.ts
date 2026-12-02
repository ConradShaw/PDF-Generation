import { fitScore, quintileOf, targetProfile } from '../rolefit/engine.js';
import { MIN_LIST_SIZE, RIASEC_AREAS, STAR_LEVELS } from './constants.js';
import type { Occupation, RatedOccupation, Riasec } from './types.js';

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

/**
 * Interest fit: correlation (-1 to 1) between the user's and the occupation's six RIASEC scores.
 * Correlation is scale-free (the user's 5-25 sums and O*NET's 1-7 ratings compare directly) and
 * does not favour occupations merely for having strong peaks. 0 when either side has no variation.
 */
export function riasecFit(user: Riasec, occupation: Riasec): number {
  const u = RIASEC_AREAS.map((a) => user[a]);
  const o = RIASEC_AREAS.map((a) => occupation[a]);
  const um = mean(u);
  const om = mean(o);
  let dot = 0;
  let uu = 0;
  let oo = 0;
  u.forEach((ui, i) => {
    dot += (ui - um) * (o[i] - om);
    uu += (ui - um) ** 2;
    oo += (o[i] - om) ** 2;
  });
  return uu === 0 || oo === 0 ? 0 : dot / Math.sqrt(uu * oo);
}

/**
 * Stage 1: only the occupations with a positive interest fit, best first. Nothing else is excluded.
 * A user whose six scores are identical (e.g. "Unsure" to every question) has no preference: every fit
 * would be 0 and the report empty, so nothing is excluded for them.
 */
export function shortlistByInterest(
  user: Riasec,
  occupations: Occupation[],
): Occupation[] {
  const scores = RIASEC_AREAS.map((a) => user[a]);
  if (scores.every((s) => s === scores[0])) return occupations;
  return occupations
    .map((occ) => ({ occ, fit: riasecFit(user, occ.riasec) }))
    .filter((x) => x.fit > 0)
    .sort((a, b) => b.fit - a.fit || a.occ.code.localeCompare(b.occ.code))
    .map((x) => x.occ);
}

/**
 * Full pipeline (owner and client, 2 Dec 2026): the interest step only removes occupations with a negative or
 * zero interest correlation; it never changes a score. Every remaining occupation is scored and starred exactly
 * as Role Fit does it (the client's workbook: same formula, same fixed star cut-offs). The report lists EVERY
 * 5-star occupation, however many; when fewer than MIN_LIST_SIZE earn 5 stars it lists the best MIN_LIST_SIZE.
 */
export function matchCareers(
  ranks: Record<string, number>,
  userRiasec: Riasec,
  occupations: Occupation[],
): RatedOccupation[] {
  const rated = shortlistByInterest(userRiasec, occupations)
    .map((occ) => {
      const score = fitScore(ranks, targetProfile(occ));
      return { occ, score, stars: quintileOf(score) };
    })
    .sort((a, b) => b.score - a.score || a.occ.title.localeCompare(b.occ.title));
  const fiveStar = rated.filter((r) => r.stars === STAR_LEVELS).length;
  return rated
    .slice(0, Math.max(fiveStar, MIN_LIST_SIZE))
    .map((s, i) => ({ code: s.occ.code, title: s.occ.title, rank: i + 1, stars: s.stars }));
}
