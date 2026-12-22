import { leadingStrengths, type Trait } from './traits.js';

/** The Shaw Strengths Matrix laid out as the Work Archetype Overview prints it: rows are functions, columns orientations. */
export const ORIENTATIONS = ['Past Reflection', 'Present Engagement', 'Future Anticipation'] as const;
export const ARCHETYPE_GRID: ReadonlyArray<{ fn: string; traits: readonly [Trait, Trait, Trait] }> = [
  { fn: 'Intuition', traits: ['Foresight', 'Confidence', 'Initiative'] },
  { fn: 'Thinking', traits: ['Curiosity', 'Objectivity', 'Fairness'] },
  { fn: 'Feeling', traits: ['Empathy', 'Tenacity', 'Prudence'] },
  { fn: 'Sensing', traits: ['Discernment', 'Practicality', 'Discipline'] },
];

export type ArchetypeCounts = {
  /** Members per strength ranked #1. A member tied for #1 is shared equally, so the counts always add up to `members`. */
  counts: Record<string, number>;
  members: number;
  /** How many members had more than one strength tied for #1. */
  tiedMembers: number;
};

export function countArchetypes(
  results: Array<{ ordered_traits: string[]; ranks: Record<string, number> }>,
): ArchetypeCounts {
  const counts: Record<string, number> = {};
  let tiedMembers = 0;
  for (const { ordered_traits, ranks } of results) {
    const leading = leadingStrengths(ordered_traits, ranks);
    if (leading.length > 1) tiedMembers++;
    for (const trait of leading) counts[trait] = (counts[trait] ?? 0) + 1 / leading.length;
  }
  return { counts, members: results.length, tiedMembers };
}
