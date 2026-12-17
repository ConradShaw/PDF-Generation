import { describe, it, expect } from 'vitest';
import { TRAITS, type Trait } from '../scoring/traits.js';
import type { Occupation } from '../careers/types.js';
import { occupations } from '../careers/data.js';
import {
  FIT_LABELS,
  POSITION_WEIGHTS,
  QUINTILE_CUTOFFS,
  alignment,
  fitScore,
  quintileOf,
  rankCandidates,
  targetProfile,
} from './engine.js';

const occupation = (requirements: Partial<Record<Trait, number>>): Occupation => ({
  code: 'X',
  title: 'Test Role',
  riasec: { R: 4, I: 4, A: 4, S: 4, E: 4, C: 4 },
  requirements: Object.fromEntries(TRAITS.map((t) => [t, requirements[t] ?? 0])) as Record<Trait, number>,
});

/** A role with no ties whose most important strength is TRAITS[0] and least important TRAITS[11]. */
const ladderRole = () => targetProfile(occupation(Object.fromEntries(TRAITS.map((t, i) => [t, 100 - i * 5]))));
/** Candidate ranks from a best-first list of strengths (rank 1 = first in the list). */
const ranksOf = (order: readonly string[]) => Object.fromEntries(order.map((t, i) => [t, i + 1]));
/** Candidate ranks for the ladder role given as ranks in role order (index 0 = the role's most important strength). */
const inRoleOrder = (ranksByPosition: number[]) => Object.fromEntries(TRAITS.map((t, i) => [t, ranksByPosition[i]]));

const ceo = () => targetProfile(occupations.find((o) => o.code === '11-1011.00')!);
const mgmtAnalysts = () => targetProfile(occupations.find((o) => o.title === 'Management Analysts')!);
const salesManagers = () => targetProfile(occupations.find((o) => o.code === '11-2022.00')!);

/** UAT 14 Dec 2026, Management Analysts: the client's column order and the two candidates' ranks in it. */
const MA_ORDER = ['Discernment', 'Objectivity', 'Curiosity', 'Discipline', 'Foresight', 'Initiative', 'Confidence', 'Tenacity', 'Fairness', 'Prudence', 'Practicality', 'Empathy'];
const maCandidate = (ranks: number[]) => Object.fromEntries(MA_ORDER.map((t, i) => [t, ranks[i]]));
const MA_FRED = maCandidate([9, 7, 12, 1, 11, 10, 6, 8, 4, 5, 3, 2]);
const MA_JANE = maCandidate([8, 2, 10, 4, 7, 6, 3, 1, 12, 11, 5, 9]);

/** UAT 14 Dec 2026, Sales Managers (no ties in O*NET): the client's column order and the two candidates' ranks. */
const SM_ORDER = ['Discipline', 'Tenacity', 'Confidence', 'Initiative', 'Foresight', 'Practicality', 'Fairness', 'Discernment', 'Objectivity', 'Empathy', 'Curiosity', 'Prudence'];
const smCandidate = (ranks: number[]) => Object.fromEntries(SM_ORDER.map((t, i) => [t, ranks[i]]));
const SM_FRED = smCandidate([8, 3, 6, 12, 2, 4, 9, 7, 10, 11, 1, 5]);
const SM_JANE = smCandidate([7, 12, 9, 8, 4, 6, 3, 11, 5, 1, 2, 10]);
/** The three sample candidates from the client's workbook, ranks given in the sheet's column order for Chief Executives. */
const SHEET_ORDER = ['Discipline', 'Foresight', 'Confidence', 'Initiative', 'Tenacity', 'Practicality', 'Objectivity', 'Curiosity', 'Fairness', 'Discernment', 'Empathy', 'Prudence'];
const sheetCandidate = (ranks: number[]) => Object.fromEntries(SHEET_ORDER.map((t, i) => [t, ranks[i]]));
const JOE_17 = sheetCandidate([1, 2, 5, 12, 8, 10, 7, 3, 6, 4, 9, 11]);
const JOE_4 = sheetCandidate([2, 4, 8, 9, 10, 12, 5, 1, 11, 6, 7, 3]);
const JOE_20 = sheetCandidate([2, 7, 8, 11, 1, 10, 5, 6, 9, 3, 4, 12]);

describe('the client\'s fixed tables', () => {
  it('has 11 position weights summing to 100%, each 0.75x the one before (the workbook\'s Weights tab)', () => {
    expect(POSITION_WEIGHTS).toHaveLength(12);
    expect(POSITION_WEIGHTS.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 4);
    for (let i = 1; i < 11; i++) expect(POSITION_WEIGHTS[i] / POSITION_WEIGHTS[i - 1]).toBeCloseTo(0.75, 2);
    expect(POSITION_WEIGHTS[0]).toBeCloseTo(0.26102, 5);
    expect(POSITION_WEIGHTS[11]).toBe(0); // the 12th position can never fall short
  });

  it('has four ascending quintile cut-offs (workbook: 30.353, 40.002, 48.617, 58.508 percent)', () => {
    expect(QUINTILE_CUTOFFS).toEqual([0.30353, 0.40002, 0.48617, 0.58508]);
  });
});

describe('targetProfile: the role as a ranked list of the 12 strengths', () => {
  it('ranks strengths 1-12 by how much the occupation demands them, most demanded first, with the position weights', () => {
    const profile = ladderRole();
    expect(profile.map((r) => r.trait)).toEqual([...TRAITS]);
    expect(profile.map((r) => r.rank)).toEqual(Array.from({ length: 12 }, (_, i) => i + 1));
    expect(profile.map((r) => r.position)).toEqual(Array.from({ length: 12 }, (_, i) => i + 1));
    expect(profile.map((r) => r.weight)).toEqual([...POSITION_WEIGHTS]);
  });

  it('puts three strengths in each category by position: Signature 1-3, Supporting 4-6, Stretch 7-9, Situational 10-12', () => {
    const cats = ladderRole().map((r) => r.category);
    expect(cats).toEqual([...Array(3).fill('Signature'), ...Array(3).fill('Supporting'), ...Array(3).fill('Stretch'), ...Array(3).fill('Situational')]);
  });

  it('gives equally demanded strengths the AVERAGE of their positions, and the next strength carries on after them (positions 2 and 3 tied: 1, 2.5, 2.5, 4)', () => {
    const profile = targetProfile(occupation({ [TRAITS[0]]: 90, [TRAITS[1]]: 80, [TRAITS[2]]: 80, [TRAITS[3]]: 70 }));
    expect(profile.slice(0, 4).map((r) => r.rank)).toEqual([1, 2.5, 2.5, 4]);
  });

  it('averages three tied strengths the way the client does: positions 7, 8, 9 tied all become 8, then 10, 11, 12 continue', () => {
    const demand: Partial<Record<Trait, number>> = {};
    TRAITS.forEach((t, i) => (demand[t] = i < 6 ? 100 - i * 5 : i < 9 ? 50 : 40 - (i - 9) * 5));
    const ranks = targetProfile(occupation(demand)).map((r) => r.rank);
    expect(ranks).toEqual([1, 2, 3, 4, 5, 6, 8, 8, 8, 10, 11, 12]);
  });

  it('gives tied strengths a shared rank AND the average of their positions\' weights (UAT 17 Dec 2026)', () => {
    const profile = targetProfile(occupation({ [TRAITS[0]]: 90, [TRAITS[1]]: 80, [TRAITS[2]]: 80, [TRAITS[3]]: 70 }));
    const shared = (POSITION_WEIGHTS[1] + POSITION_WEIGHTS[2]) / 2;
    // The other eight strengths have no demand set, so they tie too; only the first four are checked here.
    expect(profile.slice(0, 4).map((r) => r.weight)).toEqual([POSITION_WEIGHTS[0], shared, shared, POSITION_WEIGHTS[3]]);
    expect(profile[1].rank).toBe(profile[2].rank);
    expect(profile.reduce((sum, r) => sum + r.weight, 0)).toBeCloseTo(1, 4);
  });

  it('reads Management Analysts as the client does: pairs tied at 3.5 and 7.5, sharing weights 12.848% and 4.065%', () => {
    const profile = mgmtAnalysts();
    expect(profile.map((r) => r.trait)).toEqual(MA_ORDER);
    expect(profile.map((r) => r.rank)).toEqual([1, 2, 3.5, 3.5, 5, 6, 7.5, 7.5, 9, 10, 11, 12]);
    expect(profile.map((r) => +(r.weight * 100).toFixed(3))).toEqual([26.102, 19.577, 12.848, 12.848, 8.259, 6.194, 4.065, 4.065, 2.613, 1.96, 1.47, 0]);
  });

  it('keeps tied strengths in the fixed SSM order, so the profile never changes between runs', () => {
    const profile = targetProfile(occupation({ [TRAITS[5]]: 50, [TRAITS[2]]: 50, [TRAITS[9]]: 80 }));
    expect(profile.slice(0, 3).map((r) => r.trait)).toEqual([TRAITS[9], TRAITS[2], TRAITS[5]]);
    expect(profile[1].rank).toBe(profile[2].rank);
  });

  it('a tie across the Signature/Supporting boundary shares one rank but each strength keeps the category of its position', () => {
    const demand: Partial<Record<Trait, number>> = {};
    TRAITS.forEach((t, i) => (demand[t] = i < 2 ? 100 - i * 5 : i < 4 ? 80 : 60 - i * 3));
    const profile = targetProfile(occupation(demand));
    expect(profile[2].rank).toBe(3.5);
    expect(profile[3].rank).toBe(3.5);
    expect([profile[2].category, profile[3].category]).toEqual(['Signature', 'Supporting']);
  });

  it('reads the real Chief Executives data as the client\'s sheet does: Discipline first, Foresight and Confidence tied at 2.5, Prudence last', () => {
    const profile = ceo();
    expect(profile[0].trait).toBe('Discipline');
    expect(profile.filter((r) => r.rank === 2.5).map((r) => r.trait).sort()).toEqual(['Confidence', 'Foresight']);
    expect(profile[11].trait).toBe('Prudence');
    expect(profile.map((r) => r.rank)).toEqual([1, 2.5, 2.5, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  });
});

describe('fitScore: the client\'s workbook formula', () => {
  it('scores Management Analysts (ties at 3.5 and 7.5) with averaged tie weights: Fred 24.1%, Jane 53.9%', () => {
    // Under the 14 Dec rule (each tied strength kept its own position's weight) these were 21.9% and 52.3%.
    const profile = mgmtAnalysts();
    expect(fitScore(MA_FRED, profile) * 100).toBeCloseTo(24.09, 2);
    expect(fitScore(MA_JANE, profile) * 100).toBeCloseTo(53.9, 2);
  });

  it('uses the client\'s maximum gaps for tied ranks: worst-case rank minus role rank (11, 9, 6.5, 5.5, 3, 1, then 0)', () => {
    const profile = mgmtAnalysts();
    const reversed = Object.fromEntries(profile.map((r) => [r.trait, 13 - r.position]));
    // A fully reversed candidate falls short by exactly the maximum gap everywhere, so scores exactly 0.
    expect(fitScore(reversed, profile)).toBeCloseTo(0, 10);
    // With the pair tied at 3.5 sharing 12.848%, the worst possible total is 6.48456.
    const worst = profile.reduce((sum, r, p) => sum + r.weight * [11, 9, 6.5, 5.5, 3, 1, 0, 0, 0, 0, 0, 0][p], 0);
    expect(worst).toBeCloseTo(6.48456, 4);
  });

  it('scores Sales Managers, which has no ties, with the plain formula: Fred 46.6%, Jane 24.1%', () => {
    // The client\'s sheet showed 47.1% and 23.9%: those figures only come out with the 3.5/7.5 tie adjustment applied,
    // which Sales Managers does not have in the O*NET data (82.3, 82, 80, 69... all distinct).
    const profile = salesManagers();
    expect(profile.map((r) => r.rank)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    expect(fitScore(SM_FRED, profile) * 100).toBeCloseTo(46.6, 1);
    expect(fitScore(SM_JANE, profile) * 100).toBeCloseTo(24.1, 1);
  });

  it('scores the three Chief Executives sample candidates with averaged tie weights: 72.1%, 56.0%, 53.8%, as the client\'s workbook does', () => {
    // These are the client's original workbook figures; the 14 Dec own-weight rule had given 71.3%, 54.7%, 53.6%.
    const profile = ceo();
    expect(fitScore(JOE_17, profile) * 100).toBeCloseTo(72.12, 2);
    expect(fitScore(JOE_4, profile) * 100).toBeCloseTo(56.0, 2);
    expect(fitScore(JOE_20, profile) * 100).toBeCloseTo(53.76, 2);
  });

  it('is exactly 1 for a candidate whose ranks equal the role\'s, and 0 for the completely reversed candidate of a role with no ties', () => {
    const profile = ladderRole();
    expect(fitScore(ranksOf(TRAITS), profile)).toBe(1);
    expect(fitScore(ranksOf([...TRAITS].reverse()), profile)).toBeCloseTo(0, 10);
  });

  it('only counts a strength the candidate ranks WORSE than the role: ranking one better than the role asks costs nothing', () => {
    const profile = ladderRole();
    // Swap positions 5 and 6: the position-5 strength drops one place (costs w5), the position-6 strength rises one (free).
    const swapped = inRoleOrder([1, 2, 3, 4, 6, 5, 7, 8, 9, 10, 11, 12]);
    const worst = [11, 9, 7, 5, 3, 1].reduce((sum, gap, p) => sum + POSITION_WEIGHTS[p] * gap, 0);
    expect(fitScore(swapped, profile)).toBeCloseTo(1 - POSITION_WEIGHTS[4] / worst, 10);
  });

  it('costs more to fall short on the strengths the role relies on most: swapping the top two is worse than swapping positions 5 and 6', () => {
    const profile = ladderRole();
    const topSwap = fitScore(inRoleOrder([2, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]), profile);
    const midSwap = fitScore(inRoleOrder([1, 2, 3, 4, 6, 5, 7, 8, 9, 10, 11, 12]), profile);
    expect(topSwap).toBeLessThan(midSwap);
  });

  it('costs the same to fall short on either of two tied strengths, since they share one weight', () => {
    const profile = ceo(); // Confidence (position 2) and Foresight (position 3) tied at 2.5
    const shortOnConfidence = { ...JOE_17, Foresight: 2, Confidence: 5 };
    const shortOnForesight = { ...JOE_17, Foresight: 5, Confidence: 2 };
    expect(fitScore(shortOnConfidence, profile)).toBeCloseTo(fitScore(shortOnForesight, profile), 12);
  });

  it('accepts tied (fractional) candidate ranks and stays finite', () => {
    const tied = Object.fromEntries(TRAITS.map((t) => [t, 6.5]));
    const score = fitScore(tied, ladderRole());
    expect(Number.isFinite(score)).toBe(true);
    expect(score).toBeLessThan(1);
  });

  it('can fall slightly below 0 for a very poor fit, which the lowest quintile absorbs', () => {
    const profile = ceo();
    const reversed = Object.fromEntries(profile.map((r) => [r.trait, 13 - r.position]));
    expect(fitScore(reversed, profile)).toBeLessThan(0.05);
    expect(quintileOf(fitScore(reversed, profile))).toBe(1);
  });
});

describe('quintileOf and the fit labels', () => {
  it('maps a score to a quintile with the fixed cut-offs, a score exactly on a cut-off belonging to the lower one', () => {
    expect(quintileOf(-0.05)).toBe(1);
    expect(quintileOf(0.30353)).toBe(1);
    expect(quintileOf(0.30354)).toBe(2);
    expect(quintileOf(0.40002)).toBe(2);
    expect(quintileOf(0.40003)).toBe(3);
    expect(quintileOf(0.48617)).toBe(3);
    expect(quintileOf(0.48618)).toBe(4);
    expect(quintileOf(0.58508)).toBe(4);
    expect(quintileOf(0.58509)).toBe(5);
    expect(quintileOf(1)).toBe(5);
  });

  it('puts the three sample candidates in the client\'s quintiles: 5th, 4th, 4th', () => {
    const profile = ceo();
    expect([JOE_17, JOE_4, JOE_20].map((c) => quintileOf(fitScore(c, profile)))).toEqual([5, 4, 4]);
  });

  it('names the quintiles one-to-one as the workbook does', () => {
    expect([...FIT_LABELS]).toEqual(['Very Weak Fit', 'Weak Fit', 'Satisfactory Fit', 'Strong Fit', 'Very Strong Fit']);
  });
});

describe('alignment: Most Aligned and Least Aligned Strength (UAT 14 and 17 Dec 2026)', () => {
  it('matches the client for Management Analysts: Fred most Discipline, least Discernment; Jane most Objectivity, least Discernment', () => {
    const profile = mgmtAnalysts();
    expect(alignment(MA_FRED, profile)).toEqual({ mostAligned: 'Discipline', leastAligned: 'Discernment' });
    expect(alignment(MA_JANE, profile)).toEqual({ mostAligned: 'Objectivity', leastAligned: 'Discernment' });
  });

  it('matches the client for Sales Managers: least aligned is the MAX weighted gap over all 12 (Fred Discipline 0.28, Jane Tenacity 0.30)', () => {
    const profile = salesManagers();
    expect(alignment(SM_FRED, profile)).toEqual({ mostAligned: 'Foresight', leastAligned: 'Discipline' });
    // Jane ranks Tenacity 12th: outside her top six, yet it is her largest gap, so it must still be shown.
    expect(alignment(SM_JANE, profile)).toEqual({ mostAligned: 'Foresight', leastAligned: 'Tenacity' });
  });

  it('gives no least aligned strength to a candidate who ranks every strength at or above the role', () => {
    expect(alignment(ranksOf(TRAITS), ladderRole())).toEqual({ mostAligned: TRAITS[0], leastAligned: null });
  });

  it('picks as most aligned the strength the role needs most with no shortfall, not the candidate\'s own favourite', () => {
    const candidate = ranksOf([TRAITS[2], TRAITS[1], TRAITS[0], ...TRAITS.slice(3)]);
    // TRAITS[0] is ranked 3rd against the role's 1st (short), so the most important aligned strength is TRAITS[1].
    expect(alignment(candidate, ladderRole()).mostAligned).toBe(TRAITS[1]);
  });

  it('looks at all 12 strengths, not only the candidate\'s top six (the polar opposite of Least Aligned)', () => {
    // The role's top six each fall short by one or two places. The role's 7th strength is ranked 7th by the candidate:
    // no shortfall, but outside the candidate's top six. The 14 Dec rule would have picked the role's 8th (ranked 1st).
    const candidate = inRoleOrder([2, 3, 4, 5, 6, 8, 7, 1, 9, 10, 11, 12]);
    expect(alignment(candidate, ladderRole()).mostAligned).toBe(TRAITS[6]);
  });

  it('leaves Most Aligned blank when every strength falls short', () => {
    const tied = Object.fromEntries(TRAITS.map((t) => [t, 12.5]));
    expect(alignment(tied, ladderRole())).toEqual({ mostAligned: null, leastAligned: TRAITS[0] });
  });

  it('for a candidate tied at 6.5 everywhere, names the role\'s most important strength ranked 6.5 or lower by the role', () => {
    const tied = Object.fromEntries(TRAITS.map((t) => [t, 6.5]));
    const profile = ceo();
    // Chief Executives ranks 1, 2.5, 2.5, 4, 5, 6, 7...: rank 7 is the first the candidate meets.
    expect(alignment(tied, profile)).toEqual({ mostAligned: profile[6].trait, leastAligned: 'Discipline' });
  });

  it('breaks an exact tie in weighted shortfall by the role\'s order (left-most wins), whatever order the candidate ranks them in', () => {
    const profile = ladderRole().map((row) => ({ ...row }));
    profile[0].weight = 0.25; // role position 1: shortfall 3 -> 0.75
    profile[1].weight = 0.75; // role position 2: shortfall 1 -> 0.75
    const candidate = inRoleOrder([4, 3, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12]);
    expect(alignment(candidate, profile).leastAligned).toBe(TRAITS[0]);
  });
});

describe('rankCandidates: the Role-Fit Analysis table', () => {
  it('ranks candidates best fit first, numbering them 1..n, and gives score, stars and label', () => {
    const rated = rankCandidates(
      [
        { id: 'a', name: 'Joe 20', ranks: JOE_20 },
        { id: 'b', name: 'Joe 17', ranks: JOE_17 },
        { id: 'c', name: 'Joe 4', ranks: JOE_4 },
      ],
      ceo(),
    );
    expect(rated.map((r) => r.name)).toEqual(['Joe 17', 'Joe 4', 'Joe 20']);
    expect(rated.map((r) => r.rank)).toEqual([1, 2, 3]);
    expect(rated.map((r) => r.score.toFixed(1))).toEqual(['72.1', '56.0', '53.8']);
    expect(rated.map((r) => r.stars)).toEqual([5, 4, 4]);
    expect(rated.map((r) => r.fitLabel)).toEqual(['Very Strong Fit', 'Strong Fit', 'Strong Fit']);
  });

  it('gives stars from fixed cut-offs, not from the other candidates: a lone perfect candidate has 5 stars and a lone reversed one has 1', () => {
    const profile = ladderRole();
    const [perfect] = rankCandidates([{ id: '1', name: 'Perfect', ranks: ranksOf(TRAITS) }], profile);
    const [worst] = rankCandidates([{ id: '2', name: 'Worst', ranks: ranksOf([...TRAITS].reverse()) }], profile);
    expect(perfect.stars).toBe(5);
    expect(perfect.fitLabel).toBe('Very Strong Fit');
    expect(worst.stars).toBe(1);
    expect(worst.fitLabel).toBe('Very Weak Fit');
  });

  it('gives a candidate the same stars whoever else is in the report', () => {
    const profile = ceo();
    const alone = rankCandidates([{ id: 'a', name: 'Joe 4', ranks: JOE_4 }], profile)[0];
    const crowd = rankCandidates(
      [
        { id: 'a', name: 'Joe 4', ranks: JOE_4 },
        { id: 'b', name: 'Joe 17', ranks: JOE_17 },
        { id: 'c', name: 'Joe 20', ranks: JOE_20 },
      ],
      profile,
    ).find((r) => r.id === 'a')!;
    expect(crowd.stars).toBe(alone.stars);
    expect(crowd.score).toBeCloseTo(alone.score, 10);
  });

  it('orders candidates with identical scores by name', () => {
    const profile = ladderRole();
    const same = ranksOf(TRAITS);
    const rated = rankCandidates(
      [
        { id: '1', name: 'Zed', ranks: same },
        { id: '2', name: 'Amy', ranks: same },
      ],
      profile,
    );
    expect(rated.map((r) => r.name)).toEqual(['Amy', 'Zed']);
    expect(rated[0].stars).toBe(rated[1].stars);
  });

  it('attaches each candidate\'s most and least aligned strength', () => {
    const rated = rankCandidates(
      [
        { id: 'f', name: 'Fred Citizen', ranks: SM_FRED },
        { id: 'j', name: 'Jane Citizen', ranks: SM_JANE },
      ],
      salesManagers(),
    );
    expect(rated.map((r) => [r.name, r.mostAligned, r.leastAligned])).toEqual([
      ['Fred Citizen', 'Foresight', 'Discipline'],
      ['Jane Citizen', 'Foresight', 'Tenacity'],
    ]);
  });

  it('handles a single candidate and an empty list', () => {
    expect(rankCandidates([], ladderRole())).toEqual([]);
    expect(rankCandidates([{ id: '1', name: 'Only', ranks: ranksOf(TRAITS) }], ladderRole())).toHaveLength(1);
  });
});
