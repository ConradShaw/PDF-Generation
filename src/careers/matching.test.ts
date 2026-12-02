import { describe, it, expect } from 'vitest';
import { TRAITS, type Trait } from '../scoring/traits.js';
import {
  riasecFit,
  shortlistByInterest,
  matchCareers,
} from './matching.js';
import type { Occupation, Riasec } from './types.js';

/** Strict ladder: TRAITS[0] is rank 1, TRAITS[11] is rank 12. */
const ladderRanks = (): Record<string, number> =>
  Object.fromEntries(TRAITS.map((t, i) => [t, i + 1]));

const flatRequirements = (value: number): Record<Trait, number> =>
  Object.fromEntries(TRAITS.map((t) => [t, value])) as Record<Trait, number>;

/** A different requirement profile (shape) for each seed. */
const shapedRequirements = (seed: number): Record<Trait, number> =>
  Object.fromEntries(TRAITS.map((t, j) => [t, ((seed + 1) * (j + 3) * 37) % 101])) as Record<Trait, number>;

function occ(
  code: string,
  riasec: Partial<Riasec>,
  requirements: Record<Trait, number> = flatRequirements(50),
): Occupation {
  return {
    code,
    title: code,
    riasec: { R: 4, I: 4, A: 4, S: 4, E: 4, C: 4, ...riasec },
    requirements,
  };
}

const investigativeUser: Riasec = { R: 5, I: 25, A: 10, S: 10, E: 10, C: 5 };

describe('riasecFit (correlation, -1 to 1)', () => {
  it('is +1 for the same shape and -1 for the opposite shape', () => {
    const a: Riasec = { R: 1, I: 2, A: 3, S: 4, E: 5, C: 6 };
    expect(riasecFit(a, { R: 2, I: 4, A: 6, S: 8, E: 10, C: 12 })).toBeCloseTo(1, 9);
    expect(riasecFit(a, { R: 6, I: 5, A: 4, S: 3, E: 2, C: 1 })).toBeCloseTo(-1, 9);
  });

  it('is positive when the occupation peaks where the user peaks, negative where the user is weakest', () => {
    expect(riasecFit(investigativeUser, occ('sci', { I: 7, R: 1 }).riasec)).toBeGreaterThan(0);
    expect(riasecFit(investigativeUser, occ('mech', { R: 7, I: 1 }).riasec)).toBeLessThan(0);
  });

  it('is scale-free: the same preference gives the same fit whether answers are scored 0-25 or 0-100', () => {
    const scaled: Riasec = { R: 20, I: 100, A: 40, S: 40, E: 40, C: 20 };
    const o = occ('sci', { I: 7, R: 1 }).riasec;
    expect(riasecFit(scaled, o)).toBeCloseTo(riasecFit(investigativeUser, o), 9);
  });

  it('is 0, not NaN, when either profile has no variation', () => {
    const flat: Riasec = { R: 15, I: 15, A: 15, S: 15, E: 15, C: 15 };
    expect(riasecFit(flat, occ('x', { I: 7, R: 1 }).riasec)).toBe(0);
    expect(riasecFit(investigativeUser, occ('flat', {}).riasec)).toBe(0);
  });
});

describe('shortlistByInterest', () => {
  const candidates = [
    occ('best', { I: 7, R: 1 }),
    occ('good', { I: 6, S: 5, R: 2 }),
    occ('opposite', { R: 7, I: 1 }),
    occ('flat', {}),
  ];

  it('keeps every occupation with a positive interest fit and drops the rest: there is no cap on the pool', () => {
    const many = Array.from({ length: 300 }, (_, i) => occ(`sci${i}`, { I: 7, R: 1 }));
    expect(shortlistByInterest(investigativeUser, [...many, ...candidates])).toHaveLength(302);
  });

  it('orders the shortlist best fit first, and breaks exact ties by occupation code so results never depend on input order', () => {
    const tiedB = occ('b-code', { I: 7, R: 1 });
    const tiedA = occ('a-code', { I: 7, R: 1 });
    const [best, good] = candidates;
    // best, tiedA and tiedB fit identically; 'good' fits less well. Input order is deliberately scrambled.
    const ordered = shortlistByInterest(investigativeUser, [tiedB, good, best, tiedA]).map((o) => o.code);
    expect(ordered).toEqual(['a-code', 'b-code', 'best', 'good']);
  });

  it('never includes an occupation that fits the user\'s interests negatively or not at all, even when the shortlist has room', () => {
    const kept = shortlistByInterest(investigativeUser, candidates);
    expect(kept.map((o) => o.code).sort()).toEqual(['best', 'good']);
  });

  it('keeps every occupation for a user with no interest preference, instead of silently producing an empty report', () => {
    // Answering "Unsure" to all 30 questions gives six identical scores.
    const flat: Riasec = { R: 15, I: 15, A: 15, S: 15, E: 15, C: 15 };
    expect(shortlistByInterest(flat, candidates)).toHaveLength(candidates.length);
  });
});

describe('matchCareers', () => {
  const science = Array.from({ length: 60 }, (_, i) => occ(`sci${i}`, { I: 7, R: 1 }, shapedRequirements(i)));
  const trades = Array.from({ length: 60 }, (_, i) => occ(`trade${i}`, { R: 7, I: 1 }, shapedRequirements(i)));

  const perfectReq = Object.fromEntries(TRAITS.map((t, i) => [t, 100 - i * 8])) as Record<Trait, number>;
  const reversedReq = Object.fromEntries(TRAITS.map((t, i) => [t, i * 8])) as Record<Trait, number>;

  it('drops negative-interest occupations, and numbers the list 1..n best first', () => {
    const result = matchCareers(ladderRanks(), investigativeUser, [...science, ...trades]);
    expect(result.length).toBeGreaterThanOrEqual(25);
    expect(result.every((r) => r.code.startsWith('sci'))).toBe(true);
    expect(result.map((r) => r.rank)).toEqual(result.map((_, i) => i + 1));
  });

  it('lists EVERY 5-star occupation, not just 25: a client who earns 60 five-star matches sees all 60', () => {
    const fives = Array.from({ length: 60 }, (_, i) => occ(`five${i}`, { I: 7, R: 1 }, perfectReq));
    const result = matchCareers(ladderRanks(), investigativeUser, fives);
    expect(result).toHaveLength(60);
    expect(result.every((r) => r.stars === 5)).toBe(true);
  });

  it('with fewer than 25 five-star matches still lists the best 25, so the report is never nearly empty', () => {
    const fives = Array.from({ length: 3 }, (_, i) => occ(`five${i}`, { I: 7, R: 1 }, perfectReq));
    const weak = Array.from({ length: 40 }, (_, i) => occ(`weak${i}`, { I: 7, R: 1 }, reversedReq));
    const result = matchCareers(ladderRanks(), investigativeUser, [...fives, ...weak]);
    expect(result).toHaveLength(25);
    expect(result.slice(0, 3).map((r) => r.stars)).toEqual([5, 5, 5]);
    expect(result[24].stars).toBeLessThan(5);
  });

  it('stars are the Role Fit stars of the same person and occupation, whatever else is in the list', () => {
    const perfect = occ('perfect', { I: 7, R: 1 }, Object.fromEntries(TRAITS.map((t, i) => [t, 100 - i * 8])) as Record<Trait, number>);
    const reversed = occ('reversed', { I: 7, R: 1 }, Object.fromEntries(TRAITS.map((t, i) => [t, i * 8])) as Record<Trait, number>);
    const alone = matchCareers(ladderRanks(), investigativeUser, [perfect, reversed]);
    const crowd = matchCareers(ladderRanks(), investigativeUser, [perfect, reversed, ...science]);
    for (const code of ['perfect', 'reversed']) {
      expect(crowd.find((r) => r.code === code)?.stars ?? 1).toBe(alone.find((r) => r.code === code)!.stars);
    }
    expect(alone.find((r) => r.code === 'perfect')!.stars).toBe(5);
    expect(alone.find((r) => r.code === 'reversed')!.stars).toBe(1);
  });

  it('interest never changes a score: a worse interest fit with a better strengths fit still ranks higher', () => {
    const perfect = Object.fromEntries(TRAITS.map((t, i) => [t, 100 - i * 8])) as Record<Trait, number>;
    const strongInterest = Array.from({ length: 200 }, (_, i) => occ(`strong${i}`, { I: 7, R: 1 }, shapedRequirements(i)));
    const weakerInterest = occ('a-weak', { I: 5, R: 3 }, perfect);
    const result = matchCareers(ladderRanks(), investigativeUser, [...strongInterest, weakerInterest]);
    expect(result[0].code).toBe('a-weak');
  });

  it('returns fewer than 25 only when fewer occupations pass the interest filter', () => {
    expect(matchCareers(ladderRanks(), investigativeUser, [...science.slice(0, 5), ...trades])).toHaveLength(5);
  });

  it('does not expose the underlying score to templates', () => {
    const [first] = matchCareers(ladderRanks(), investigativeUser, science);
    expect(first).not.toHaveProperty('score');
  });
});
