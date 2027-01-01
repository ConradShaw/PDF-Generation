import { describe, it, expect } from 'vitest';
import { ladderBundle } from '../../tests/fixtures/bundle.js';
import { strengthDefinition } from '../careers/data.js';
import { buildSurveyResultsFromDb } from './fromAnswers.js';
import { rankAssessment } from './rankAssessment.js';
import { rankTraits, unresolvedTopTie } from './tieBreaker.js';
import { TRAITS, emptyResults, type SurveyResults } from './traits.js';

/** The worked example in the UAT of 1 Jan 2027: A, B and C each have 7 wins, form a circle, and share an SoS of 36. */
function clientExample(): { results: SurveyResults; name: Record<string, string> } {
  const name = Object.fromEntries('ABCDEFGHIJKL'.split('').map((l, i) => [l, TRAITS[i]]));
  const wins: Record<string, string> = { A: 'BDEFHIK', B: 'CDEGHIJ', C: 'ADEFGIJ' };
  const target: Record<string, number> = { D: 5, E: 6, F: 5, G: 6, H: 5, I: 2, J: 5, K: 6, L: 5 };
  const beats = new Map<string, Set<string>>(Object.entries(wins).map(([k, v]) => [k, new Set(v)]));
  const rest = Object.keys(target);
  for (const r of rest) beats.set(r, new Set(['A', 'B', 'C'].filter((t) => !wins[t].includes(r))));
  // Settle the 36 games among D..L so that every one reaches its stated score.
  const games = rest.flatMap((x, i) => rest.slice(i + 1).map((y) => [x, y]));
  const solve = (g: number): boolean => {
    if (g === games.length) return rest.every((r) => beats.get(r)!.size === target[r]);
    const [x, y] = games[g];
    for (const [w, l] of [[x, y], [y, x]]) {
      if (beats.get(w)!.size >= target[w]) continue;
      beats.get(w)!.add(l);
      const left = (r: string) => games.slice(g + 1).filter((m) => m.includes(r)).length;
      if ([x, y].every((r) => beats.get(r)!.size + left(r) >= target[r]) && solve(g + 1)) return true;
      beats.get(w)!.delete(l);
    }
    return false;
  };
  expect(solve(0)).toBe(true);
  const results = emptyResults();
  for (const [w, ls] of beats) for (const l of ls) results[name[w]][name[l]] = 1;
  return { results, name };
}

describe('3 or more strengths tied for #1', () => {
  const { results, name } = clientExample();
  const abc = [name.A, name.B, name.C];

  it('finds the unresolved tie, alphabetically, in the client\'s worked example', () => {
    expect(unresolvedTopTie(results)).toEqual([...abc].sort());
    for (const t of abc) expect(rankTraits(results).ranks[t]).toBe(2);
  });

  it('ranks the chosen strength #1 and re-runs the tie-breaker on the other two, leaving every other rank alone', () => {
    const before = rankTraits(results).ranks;
    // B beats C, C beats A, A beats B: that head-to-head decides 2nd and 3rd.
    for (const [choice, second, third] of [['A', 'B', 'C'], ['B', 'C', 'A'], ['C', 'A', 'B']]) {
      const { ordered, ranks } = rankTraits(results, name[choice]);
      expect(ordered.slice(0, 3)).toEqual([name[choice], name[second], name[third]]);
      expect([ranks[name[choice]], ranks[name[second]], ranks[name[third]]]).toEqual([1, 2, 3]);
      for (const t of TRAITS.filter((t) => !abc.includes(t))) expect(ranks[t]).toBe(before[t]);
    }
  });

  it('ignores a choice that is not one of the tied strengths, or when there is no tie at all', () => {
    expect(rankTraits(results, name.D)).toEqual(rankTraits(results));
    const ladder = ladderBundle({}, { topStrengthChoice: 'Empathy' });
    expect(rankAssessment(ladder).ranks.Initiative).toBe(1);
    expect(unresolvedTopTie(buildSurveyResultsFromDb(ladder.answers, ladder.questions, ladder.options))).toEqual([]);
  });

  it('has a one-line definition to show for every strength', () => {
    for (const t of TRAITS) expect(strengthDefinition(t), t).toMatch(/^The capacity to .+\.$/);
  });
});
