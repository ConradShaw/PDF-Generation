import { careerCopy, individualCopy, profileCopy } from '../copy/index.js';
import { STAR_LEVELS } from '../careers/constants.js';
import type { RatedOccupation, Riasec } from '../careers/types.js';
import { escapeHtml } from '../html.js';
import { fileSafe } from '../filenames.js';
import { formatLongDate, logoDataUri } from './individual.js';
import {
  archetypePage,
  matrixPage,
  overviewPage,
  pageHeader,
  paragraphs,
  rankedStrengthsPage,
  reportDocument,
  titlePage,
} from './shell.js';

/** Mini-IP Holland-area scores are 0–20; bars use this fixed domain (UAT). */
const INTEREST_SCALE_MAX = 20;

const CAREER_CSS = `
  .bar-row { display: flex; align-items: center; gap: 8px; margin: 3px 0; font-size: 10.5px; }
  .bar-label { width: 90px; flex-shrink: 0; }
  .bar-track { flex: 1; background: #eee; height: 12px; }
  .bar-fill { background: #4d93d9; height: 12px; }
  .bar-score { width: 22px; flex-shrink: 0; text-align: right; color: #555; }
  .bar-axis { display: flex; align-items: center; gap: 8px; margin: 4px 0 0; font-size: 9px; color: #666; }
  .bar-axis-spacer { width: 90px; flex-shrink: 0; }
  .bar-axis-track { flex: 1; display: flex; justify-content: space-between; border-top: 1px solid #ccc; padding-top: 2px; }
  .bar-axis-score-spacer { width: 22px; flex-shrink: 0; }
  table.matches { width: 100%; border-collapse: collapse; font-size: 11px; }
  table.matches td { border-bottom: 1px solid #ddd; padding: 3px 4px; }
  table.matches td.rank { width: 34px; font-weight: bold; color: #555; }
  table.matches td.stars { width: 110px; white-space: nowrap; }
  table.matches tr { page-break-inside: avoid; }
  .attribution { font-size: 8.5px; margin-top: 14px; color: #444; }
  table.legend { width: 100%; border-collapse: collapse; font-size: 9px; margin-top: 18px; }
  table.legend th, table.legend td { border: 1px solid #000; padding: 4px 5px; vertical-align: top; }
  table.legend th { background: #f3f3f3; }
  table.legend td.score { width: 52px; text-align: center; font-weight: bold; }
  table.legend td.name { width: 82px; }
  .interests-gap { margin-top: 18px; }
`;

const star = (fill: string) =>
  `<svg width="14" height="14" viewBox="0 0 24 24" style="vertical-align:middle"><polygon fill="${fill}" points="12,1.5 15.1,8.6 22.8,9.3 17,14.4 18.8,22 12,18 5.2,22 7,14.4 1.2,9.3 8.9,8.6"/></svg>`;

export function starsHtml(n: number): string {
  return `<span data-stars="${n}">${star('#ba9354').repeat(n)}${star('#d9d9d9').repeat(STAR_LEVELS - n)}</span>`;
}

/** Colours for the six interest bars and the legend beneath them, in the fixed R-I-A-S-E-C order. */
const AREA_COLORS = ['#4d93d9', '#8a6fbf', '#c46a9c', '#d99a4d', '#4dbf9a', '#8c8c8c'];

function interestBarWidth(score: number): number {
  const pct = Math.round((score / INTEREST_SCALE_MAX) * 100);
  return Math.max(0, Math.min(100, pct));
}

function interestBars(riasec: Riasec): string {
  const rows = (Object.keys(careerCopy.areas) as Array<keyof Riasec>)
    .map((a, i) => {
      const score = riasec[a];
      return `<div class="bar-row"><div class="bar-label">${careerCopy.areas[a]}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${interestBarWidth(score)}%;background:${AREA_COLORS[i]}"></div></div>
        <div class="bar-score">${score}</div></div>`;
    })
    .join('');
  const axis = `<div class="bar-axis" data-scale="0-${INTEREST_SCALE_MAX}">
      <div class="bar-axis-spacer"></div>
      <div class="bar-axis-track"><span>0</span><span>${INTEREST_SCALE_MAX}</span></div>
      <div class="bar-axis-score-spacer"></div>
    </div>`;
  return rows + axis;
}

/**
 * The key under the chart, as the template supplies it (UAT v8): one row per interest area in the
 * fixed R-I-A-S-E-C order, with its O*NET description and the person's raw score. Printing the
 * scores again means the legend stays useful in black and white, where the bar colours are lost.
 */
function interestLegend(riasec: Riasec): string {
  const rows = (Object.keys(careerCopy.areas) as Array<keyof Riasec>)
    .map((a, i) => {
      const description = careerCopy.areaDescriptions[a] ?? '';
      return `<tr>
        <td class="score">${riasec[a]}</td>
        <td class="name"><span class="legend-swatch" style="background:${AREA_COLORS[i]}"></span>${careerCopy.areas[a]}</td>
        <td>${escapeHtml(description)}</td>
      </tr>`;
    })
    .join('');
  return `<table class="legend">
      <thead><tr>
        <th>${careerCopy.legendScoreHeading}</th>
        <th>Interest</th>
        <th>${careerCopy.legendHeading}</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table>
    <p class="legend-note">${careerCopy.legendNote}</p>`;
}

/** "A, B and C" */
function joinList(items: string[]): string {
  return items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
}

/**
 * One-sentence summary: the user's two strongest interest areas and their top three strengths.
 * A user with no interest preference (all six scores equal) gets the strengths clause only.
 */
export function summarySentence(riasec: Riasec, topStrengths: string[]): string {
  const areas = (Object.keys(careerCopy.areas) as Array<keyof Riasec>)
    .map((a, i) => ({ name: careerCopy.areas[a], score: riasec[a], i }))
    .sort((a, b) => b.score - a.score || a.i - b.i);
  const hasPreference = areas[0].score !== areas[areas.length - 1].score;
  const strengths = joinList(topStrengths);
  return hasPreference
    ? careerCopy.summaryBoth.replace('{areas}', joinList(areas.slice(0, 2).map((a) => a.name))).replace('{strengths}', strengths)
    : careerCopy.summaryStrengthsOnly.replace('{strengths}', strengths);
}

/**
 * Paid report. UAT v8: identical to the free Strength Profile (same title page with the logo, ABN
 * and disclaimers, overview, SSM Matrix, one-page Work Archetype and the ranked strengths with
 * their how-to-read box), plus two sections: O*NET® RIASEC Career Interests and Career Matches.
 * The shared pages come from `shell.ts`, so the two reports cannot drift apart again.
 * Occupations are shown as stars only; within a star level they are alphabetical.
 */
export function renderCareerHtml(opts: {
  first: string;
  last: string;
  dateStr: string;
  orderedTraits: string[];
  ranks: Record<string, number>;
  riasec: Riasec;
  matches: RatedOccupation[];
  /** One Work Archetype per strength, best-ranked first. */
  archetypes: Array<{ trait: string; text: string }>;
  attribution: string;
}): string {
  const copy = careerCopy;
  const name = `${opts.first} ${opts.last}`;
  const logo = logoDataUri();
  const matchRows = [...opts.matches]
    .sort((a, b) => a.rank - b.rank)
    .map(
      (m) =>
        `<tr><td class="rank">${m.rank}</td><td class="stars">${starsHtml(m.stars)}</td><td>${escapeHtml(m.title)}</td></tr>`,
    )
    .join('');
  const summary = summarySentence(opts.riasec, opts.orderedTraits.slice(0, 3));

  const body = [
    titlePage({ title: copy.reportTitle, name, dateStr: opts.dateStr, legal: profileCopy.legal }),
    overviewPage({ name, page: 2, copy: { ...profileCopy, contents: profileCopy.contentsCareer } }),
    matrixPage({ name, page: 3, copy: profileCopy }),
    archetypePage({
      name,
      page: 4,
      heading: profileCopy.archetypeHeading,
      intro: profileCopy.archetypeIntro,
      introTied: profileCopy.archetypeIntroTied,
      // The page uses the #1 strength only, so it matches the free Strength Profile exactly.
      archetypes: opts.archetypes.slice(0, 1),
    }),
    rankedStrengthsPage({
      name,
      page: 5,
      orderedTraits: opts.orderedTraits,
      ranks: opts.ranks,
      copy: {
        heading: profileCopy.strengthsHeading,
        note: profileCopy.howToReadStrengths,
        descriptions: individualCopy.descriptions,
      },
    }).html,
    `
  <section class="page">
    ${pageHeader(name, 6, copy.interestsHeading)}
    <p style="font-size:10px">${copy.interestsNote}</p>
    <div class="interests-gap">
      ${interestBars(opts.riasec)}
    </div>
    ${interestLegend(opts.riasec)}
  </section>`,
    `
  <section class="page">
    ${pageHeader(name, 7, copy.matchesHeading)}
    <p style="font-size:10px">${copy.matchesNote}</p>
    <table class="matches"><tbody>${matchRows}</tbody></table>
    <p><b>${escapeHtml(summary)}</b></p>
    <div class="info">${copy.fitNotCompetence.join('<br/>')}</div>
    <div class="attribution">${escapeHtml(opts.attribution)}<br/>${copy.attribution}</div>
    <div class="footer-row" style="margin-top:20px">
      ${logo ? `<img src="${logo}" alt="ShawSight"/>` : ''}
      <div>ShawSight Pty Ltd &nbsp;|&nbsp; ABN: 38688414557</div>
    </div>
  </section>`,
  ].join('');

  return reportDocument(CAREER_CSS, body);
}

export function careerFilename(first: string, last: string, dateStr: string): string {
  return `SSM_Career_Matches_${fileSafe(first)}_${fileSafe(last)}_${dateStr}.pdf`;
}
