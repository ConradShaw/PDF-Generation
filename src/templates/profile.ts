import { individualCopy, profileCopy } from '../copy/index.js';
import { escapeHtml } from '../html.js';
import { fileSafe } from '../filenames.js';
import {
  archetypePage,
  matrixPage,
  overviewPage,
  rankedStrengthsPage,
  reportDocument,
  titlePage,
  workArchetypesPage,
} from './shell.js';

const PROFILE_CSS = `
  .locked { border: 2px dashed #ba9354; padding: 14px; margin-top: 16px; font-size: 11.5px; line-height: 1.5; }
  .locked h3 { margin: 0 0 6px; font-size: 15px; }
  .cta { display: inline-block; margin-top: 8px; background: #007697; color: #fff; padding: 8px 14px; text-decoration: none; font-weight: bold; }
`;

/**
 * Free report (UAT v7/v8): title page, overview, the SSM Matrix, the Work Archetypes Matrix, a full page for the Work Archetype
 * of the #1 strength only, then the 12 ranked strengths with the link to unlock Career Matches.
 *
 * The first six pages come from `shell.ts`, which the paid Career Matches report renders too, so
 * the free report is exactly the shared part of the paid one.
 *
 * `orderedTraits[0]` is the #1 strength; on a rank-1 tie the tie-breaker has already put the
 * alphabetically-first tied strength there, and every tied strength is passed in `archetypes`.
 */
export function renderProfileHtml(opts: {
  first: string;
  last: string;
  dateStr: string;
  orderedTraits: string[];
  ranks: Record<string, number>;
  /** Archetype(s) of the #1 strength: several when strengths tie for first. */
  archetypes: Array<{ trait: string; text: string }>;
  unlockUrl: string;
}): string {
  const copy = profileCopy;
  const name = `${opts.first} ${opts.last}`;
  const bullets = copy.lockedBullets.map((b) => `<li>${b}</li>`).join('');

  const locked = `<div class="locked">
      <h3>${copy.lockedHeading}</h3>
      <p>${copy.lockedIntro}</p>
      <ul>${bullets}</ul>
      <a class="cta" href="${escapeHtml(opts.unlockUrl)}">${copy.unlockButton}</a>
      <div style="margin-top:6px; font-size:9px; word-break:break-all;">${escapeHtml(opts.unlockUrl)}</div>
    </div>`;

  const body = [
    titlePage({ title: copy.reportTitle, name, dateStr: opts.dateStr, legal: copy.legal }),
    overviewPage({ name, page: 2, copy }),
    matrixPage({ name, page: 3, copy }),
    workArchetypesPage({ name, page: 4, copy }),
    archetypePage({
      name,
      page: 5,
      heading: copy.archetypeHeading,
      intro: copy.archetypeIntro,
      introTied: copy.archetypeIntroTied,
      archetypes: opts.archetypes,
    }),
    rankedStrengthsPage({
      name,
      page: 6,
      orderedTraits: opts.orderedTraits,
      ranks: opts.ranks,
      copy: {
        heading: copy.strengthsHeading,
        note: copy.howToReadStrengths,
        descriptions: individualCopy.descriptions,
      },
      after: locked,
    }).html,
  ].join('');

  return reportDocument(PROFILE_CSS, body);
}

export function profileFilename(first: string, last: string, dateStr: string): string {
  return `SSM_Strength_Profile_${fileSafe(first)}_${fileSafe(last)}_${dateStr}.pdf`;
}
