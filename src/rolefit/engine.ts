import type { Occupation } from '../careers/types.js';
import { categoryForRankNumber, TRAITS, type Category, type Trait } from '../scoring/traits.js';

/**
 * Role Fit: how well each candidate's ranked strengths match the SSM profile of a target O*NET occupation.
 *
 * This follows the client's workbook ("Role mapping - v0 5 - FULL CALC") as explained in their video of
 * 24 November 2026 and shown on its Weights, Quintiles and BT Lead tabs:
 *
 *  1. The role's 12 mapped work-style values are ranked 1-12 (1 = highest). Equal values share the average
 *     of the positions they occupy (positions 3 and 4 tied -> both 3.5), and share the average of those
 *     positions' weights too (14.683% and 11.012% -> both 12.848%): UAT 17 Dec 2026.
 *  2. Per strength, the shortfall is how much WORSE the candidate ranks it than the role does:
 *     max(0, candidate rank - role rank). Ranking a strength better than the role asks costs nothing.
 *  3. Each shortfall is multiplied by the weight of the strength's position in the role (26.1% for the most
 *     important, then 0.75x per step, 11 weights summing to 100%), averaged over tied positions as in step 1.
 *  4. Score = 1 - (the candidate's weighted shortfall / the largest weighted shortfall possible), where the
 *     largest gap for position p is the worst-case rank (13 - p, a fully reversed profile) minus the role's
 *     rank, never below 0: 13 - 2p without ties, 10 - 3.5 = 6.5 for a strength tied at 3.5 in position 3.
 *     It is a fraction, shown as a percentage, and can fall slightly below 0.
 *  5. The score maps to a quintile (stars) by fixed cut-offs: the exact 20th/40th/60th/80th percentiles of
 *     the score over all 12! = 479,001,600 possible candidate profiles.
 */

/** Weights by role position 1-11, from the workbook's Weights tab (position 12 can never fall short). */
export const POSITION_WEIGHTS: readonly number[] = [26.102, 19.577, 14.683, 11.012, 8.259, 6.194, 4.646, 3.484, 2.613, 1.96, 1.47, 0].map(
  (w) => w / 100,
);

/** Exact 20th, 40th, 60th and 80th percentile fit scores (workbook's Quintiles tab). */
export const QUINTILE_CUTOFFS: readonly number[] = [0.30353, 0.40002, 0.48617, 0.58508];

/** The workbook's "job-fit category" for quintile 1 to 5. No longer printed in the report (UAT 14 Dec 2026); kept for logs and tests. */
export const FIT_LABELS = ['Very Weak Fit', 'Weak Fit', 'Satisfactory Fit', 'Strong Fit', 'Very Strong Fit'] as const;
export type FitLabel = (typeof FIT_LABELS)[number];

/**
 * One strength in the role, in role order. `rank` is the (possibly shared, fractional) rank, `position` the
 * place in the list 1-12 (ties keep the fixed SSM order), `category` follows the position, and `weight` is the
 * weight of the position, or for tied strengths the average weight of the positions they share.
 */
export type RoleProfileRow = { rank: number; position: number; trait: Trait; category: Category; weight: number };

export type Candidate = { id: string; name: string; ranks: Record<string, number> };

export type RatedCandidate = {
  id: string;
  name: string;
  rank: number;
  /** Fit score as a percentage, e.g. 72.1. Can be slightly below 0. */
  score: number;
  /** Quintile 1-5, shown as stars. */
  stars: number;
  fitLabel: FitLabel;
  /** The candidate's strength best matched to the role, or null when there is none. */
  mostAligned: Trait | null;
  /** The strength with the largest weighted shortfall against the role, or null when nothing falls short. */
  leastAligned: Trait | null;
};

const average = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;

/** Rank the 12 strengths by demand: 1 = needed most, equal demand shares the average of the positions it fills. */
export function rankDemand(requirements: Record<Trait, number>): Record<Trait, number> {
  return Object.fromEntries(
    TRAITS.map((trait) => {
      const higher = TRAITS.filter((t) => requirements[t] > requirements[trait]).length;
      const equal = TRAITS.filter((t) => requirements[t] === requirements[trait]).length;
      return [trait, higher + (equal + 1) / 2];
    }),
  ) as Record<Trait, number>;
}

/**
 * The target role as the 12 strengths in rank order, from the ranks stored with the occupation. Strengths that
 * share a rank also share the average weight of their positions; their display order stays the fixed SSM order
 * (Array.sort is stable and TRAITS is already in that order), so the profile is the same on every run.
 */
export function targetProfile(occupation: Occupation): RoleProfileRow[] {
  const ranks = occupation.ranks ?? rankDemand(occupation.requirements);
  const sorted = [...TRAITS].sort((a, b) => ranks[a] - ranks[b]);
  return sorted.map((trait, i) => {
    const position = i + 1;
    const tied = POSITION_WEIGHTS.filter((_, p) => ranks[sorted[p]] === ranks[trait]);
    return { rank: ranks[trait], position, trait, category: categoryForRankNumber(position), weight: average(tied) };
  });
}

/**
 * Biggest possible gap for a role row: a fully reversed candidate ranks position p at 13 - p, so the gap is
 * 13 - p - role rank (11, 9, 7, 5, 3, 1, 0... without ties; 6.5 and 5.5 for a pair tied at 3.5).
 */
const maxGap = (row: RoleProfileRow) => Math.max(0, 13 - row.position - row.rank);

/** Weighted shortfall of one strength: only a candidate who ranks it worse than the role counts. */
const weightedShortfall = (row: RoleProfileRow, candidateRank: number) => row.weight * Math.max(0, candidateRank - row.rank);

/** 0-1 (a fraction, can be slightly negative): 1 when the candidate ranks no strength worse than the role. */
export function fitScore(ranks: Record<string, number>, profile: RoleProfileRow[]): number {
  const worst = profile.reduce((sum, row) => sum + row.weight * maxGap(row), 0);
  const shortfall = profile.reduce((sum, row) => sum + weightedShortfall(row, ranks[row.trait]), 0);
  return 1 - shortfall / worst;
}

/** Quintile 1-5 from the fixed cut-offs. A score exactly on a cut-off belongs to the lower quintile, as in the workbook. */
export function quintileOf(score: number): number {
  return 1 + QUINTILE_CUTOFFS.filter((cutoff) => score > cutoff).length;
}

/**
 * The two strengths shown per candidate, polar opposites of each other:
 *  - Least Aligned (UAT 14 Dec 2026): the strength with the largest weighted shortfall across all 12. Null when
 *    no strength falls short.
 *  - Most Aligned (UAT 17 Dec 2026): of all 12, the strength the role needs most (lowest role rank) with no
 *    shortfall. Null when every strength falls short.
 * Equal values go to the strength more important to the role, as the template specifies ("left-most by column order").
 */
export function alignment(
  ranks: Record<string, number>,
  profile: RoleProfileRow[],
): { mostAligned: Trait | null; leastAligned: Trait | null } {
  const gaps = profile.map((row) => ({ row, gap: weightedShortfall(row, ranks[row.trait]) }));
  const byRoleOrder = (a: { row: RoleProfileRow }, b: { row: RoleProfileRow }) => a.row.rank - b.row.rank || a.row.position - b.row.position;

  const least = [...gaps].sort((a, b) => b.gap - a.gap || byRoleOrder(a, b))[0];
  const most = gaps.filter(({ row }) => ranks[row.trait] <= row.rank).sort(byRoleOrder)[0];

  return {
    mostAligned: most?.row.trait ?? null,
    leastAligned: least && least.gap > 0 ? least.row.trait : null,
  };
}

/** The Role-Fit Analysis table: candidates best fit first (ties by name), each with score, stars and strengths. */
export function rankCandidates(candidates: Candidate[], profile: RoleProfileRow[]): RatedCandidate[] {
  return candidates
    .map((c) => ({ c, score: fitScore(c.ranks, profile) }))
    .sort((a, b) => b.score - a.score || a.c.name.localeCompare(b.c.name))
    .map(({ c, score }, i) => {
      const quintile = quintileOf(score);
      return {
        id: c.id,
        name: c.name,
        rank: i + 1,
        score: score * 100,
        stars: quintile,
        fitLabel: FIT_LABELS[quintile - 1],
        ...alignment(c.ranks, profile),
      };
    });
}
