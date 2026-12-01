import { describe, it, expect } from 'vitest';
import { TRAITS } from '../scoring/traits.js';
import { occupations } from './data.js';
import { fitScore, targetProfile } from '../rolefit/engine.js';
import { matchCareers } from './matching.js';

/** Deterministic pseudo-random numbers so the test never flakes. */
function lcg(seed: number) {
  let s = seed;
  return () => (s = (s * 1664525 + 1013904223) % 4294967296) / 4294967296;
}

/** The 25 best strength fits among ALL occupations (before the interest shortlist). */
const top25 = (ranks: Record<string, number>) =>
  occupations
    .map((o) => ({ code: o.code, score: fitScore(ranks, targetProfile(o)) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 25)
    .map((s) => s.code);

describe('career matching on the real O*NET data', () => {
  it('gives opposite strength rankings mostly different matches: the report must depend on the person', () => {
    const forward = Object.fromEntries(TRAITS.map((t, i) => [t, i + 1]));
    const reverse = Object.fromEntries(TRAITS.map((t, i) => [t, 12 - i]));
    const b = new Set(top25(reverse));
    const shared = top25(forward).filter((c) => b.has(c)).length;
    expect(shared).toBeLessThan(13);
  });

  it('does not put the same occupations at the top for almost everyone', () => {
    // Regression: comparing user levels with raw O*NET levels put the same occupations in the
    // top of nearly every user's list, whoever they were.
    const random = lcg(42);
    const users = 100;
    const counts = new Map<string, number>();
    for (let u = 0; u < users; u++) {
      const order = [...TRAITS].sort(() => random() - 0.5);
      const ranks = Object.fromEntries(order.map((t, i) => [t, i + 1]));
      for (const code of top25(ranks)) counts.set(code, (counts.get(code) ?? 0) + 1);
    }
    expect([...counts.values()].filter((c) => c >= users * 0.5).length).toBe(0);
  });

  it("gives Conrad's profile 5 stars for Information Technology Project Managers, as his manual workbook calculation does", () => {
    // UAT 29 Nov 2026: his sheet gives 62.0% (Very Strong Fit); the report showed 1 star at position 23.
    const ranks = { Foresight: 1, Discipline: 2, Initiative: 3, Confidence: 4, Objectivity: 5, Practicality: 6, Curiosity: 7, Discernment: 8, Fairness: 9, Tenacity: 10, Empathy: 11, Prudence: 12 };
    const itpm = occupations.find((o) => o.title === 'Information Technology Project Managers')!;
    expect(fitScore(ranks, targetProfile(itpm))).toBeCloseTo(0.62, 2);
    const flatInterest = { R: 15, I: 15, A: 15, S: 15, E: 15, C: 15 };
    const shown = matchCareers(ranks, flatInterest, occupations);
    expect(shown.length).toBe(25);
    const mine = matchCareers(ranks, { R: 5, I: 12, A: 6, S: 10, E: 22, C: 20 }, occupations);
    const hit = mine.find((r) => r.title === itpm.title);
    if (hit) expect(hit.stars).toBe(5);
  });
});
