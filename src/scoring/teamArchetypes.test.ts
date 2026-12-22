import { describe, it, expect } from 'vitest';
import { ARCHETYPE_GRID, countArchetypes } from './teamArchetypes.js';
import { teamArchetypesHtml } from '../templates/teamArchetypes.js';
import { TRAITS } from './traits.js';

const member = (...top: string[]) => {
  const ordered = [...top, ...TRAITS.filter((t) => !top.includes(t))];
  const ranks = Object.fromEntries(ordered.map((t, i) => [t, i < top.length ? (top.length + 1) / 2 : i + 1]));
  return { ordered_traits: ordered, ranks };
};

describe('team work archetypes', () => {
  it('places each of the 12 strengths in the grid exactly once', () => {
    expect(ARCHETYPE_GRID.flatMap((r) => r.traits).sort()).toEqual([...TRAITS].sort());
  });

  it('counts each member once under their #1 strength', () => {
    const c = countArchetypes([member('Curiosity'), member('Curiosity'), member('Empathy')]);
    expect(c).toEqual({ counts: { Curiosity: 2, Empathy: 1 }, members: 3, tiedMembers: 0 });
  });

  it('shares a member tied for #1, so the counts still add up to the number of members', () => {
    const c = countArchetypes([member('Curiosity', 'Empathy', 'Fairness'), member('Curiosity')]);
    expect(c.tiedMembers).toBe(1);
    expect(Object.values(c.counts).reduce((a, b) => a + b, 0)).toBeCloseTo(2);
    expect(teamArchetypesHtml(c)).toContain('1.3');
  });

  it('prints row and column totals with their share of the team', () => {
    const html = teamArchetypesHtml(countArchetypes([member('Curiosity'), member('Fairness'), member('Foresight'), member('Empathy')]));
    expect(html).toMatch(/>2<\/span><span class="pct">50%/); // Thinking row
    expect(html).toMatch(/>3<\/span><span class="pct">75%/); // Past Reflection column
    expect(html).toMatch(/>4<\/span><span class="pct">100%/);
  });
});
