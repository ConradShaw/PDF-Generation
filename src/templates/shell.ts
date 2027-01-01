import { escapeHtml, richText } from '../html.js';
import {
  BASE_CSS,
  buildRows,
  formatLongDate,
  logoDataUri,
  rowsHtml,
  type RankRow,
} from './individual.js';
import { strengthsMatrixHtml } from './matrix.js';
import { archetypesMatrixHtml } from './archetypesmatrix.js';

/**
 * The pages the free Strength Profile and the paid Career Matches report have in common.
 *
 * UAT v8: the Career Matches report must contain everything the Strength Profile has, plus its two
 * extra sections. Keeping those pages here, and having both reports build from them, is what makes
 * that true by construction instead of by remembering to copy an edit across two templates.
 */

export const SHELL_CSS = `
  .archetype { border: 2px solid #4d93d9; background: #eef6fd; padding: 16px; margin: 14px 0; font-size: 12px; line-height: 1.6; }
  .archetype h3 { margin: 0 0 8px; font-size: 16px; }
  .archetype p { margin: 0 0 10px; }
`;

/** Paragraphs of copy: lines starting with "* " or "a) " keep their own line within one paragraph. */
export function paragraphs(items: readonly string[]): string {
  return items.map((p) => `<p>${richText(p).replace(/\n/g, '<br/>')}</p>`).join('');
}

/** The running header on every page after the title page. */
export function pageHeader(name: string, page: number, subtitle: string): string {
  return `
    <div class="hdr"><div>Shaw Strengths Matrix® Assessment</div><div>${escapeHtml(name)} | Page ${page}</div></div>
    <h2>${subtitle}</h2><div style="height:8px"></div>`;
}

export type ShellCopy = {
  overviewHeading: string;
  aboutHeading: string;
  about: readonly string[];
  contentsHeading: string;
  contents: readonly string[];
  matrixHeading: string;
  archetypesHeading: string;
  howToRead: string;
  matrix: readonly string[];
  /** One paragraph, or a list of them: both are edited by hand in profile.json, so both must work. */
  howToReadArchetypes: string | readonly string[];
};

/** Page 1: title, who it is for, the logo and ABN footer, and the legal disclaimers. */
export function titlePage(opts: {
  title: string;
  name: string;
  dateStr: string;
  legal: string;
}): string {
  const logo = logoDataUri();
  return `
  <section class="page">
    <h1>${opts.title}</h1>
    <div class="gold-bar"></div>
    <div class="box">
      <div><b>Prepared for: ${escapeHtml(opts.name)}</b></div>
      <div><b>Date: ${escapeHtml(formatLongDate(opts.dateStr))}</b></div>
    </div>
    <div class="footer-row">
      ${logo ? `<img src="${logo}" alt="ShawSight"/>` : ''}
      <div>ShawSight Pty Ltd &nbsp;|&nbsp; ABN: 38688414557</div>
    </div>
    <div class="box" style="margin-top:12px">${opts.legal}</div>
  </section>`;
}

/** Page 2: what the report is, what it is not, and its table of contents. */
export function overviewPage(opts: {
  name: string;
  page: number;
  copy: ShellCopy;
}): string {
  const c = opts.copy;
  return `
  <section class="page">
    ${pageHeader(opts.name, opts.page, c.overviewHeading)}
    <div class="box"><p><b>${c.aboutHeading}</b></p>${paragraphs(c.about)}</div>
    <div class="box"><p><b>${c.contentsHeading}</b></p>${paragraphs(c.contents)}</div>
  </section>`;
}

/** Page 3: the Shaw Strengths Matrix chart and how to read it. */
export function matrixPage(opts: {
  name: string;
  page: number;
  copy: ShellCopy;
}): string {
  const c = opts.copy;
  return `
  <section class="page">
    ${pageHeader(opts.name, opts.page, c.matrixHeading)}
    ${strengthsMatrixHtml()}
    <div class="info"><p><b>${c.howToRead}</b></p>${paragraphs(c.matrix)}</div>
  </section>`;
}

/** Page 4: the Work Archetypes Matrix chart and how to read it. */
export function workArchetypesPage(opts: {
  name: string;
  page: number;
  copy: ShellCopy;
}): string {
  const c = opts.copy;
  return `
  <section class="page">
    ${pageHeader(opts.name, opts.page, c.archetypesHeading)}
    ${archetypesMatrixHtml()}
    <div class="info"><p><b>${c.howToRead}</b></p>${paragraphs([c.howToReadArchetypes].flat())}</div>
  </section>`;
}

/**
 * Page 5: one full page for the Work Archetype, using the #1 strength only (UAT v7/v8).
 * Every strength tied for first is shown, each labelled with its own name.
 */
export function archetypePage(opts: {
  name: string;
  page: number;
  heading: string;
  intro: string;
  introTied: string;
  archetypes: Array<{ trait: string; text: string }>;
}): string {
  const tied = opts.archetypes.length > 1;

  const intro = (tied ? opts.introTied : opts.intro).replace(
  '{trait}',
  opts.archetypes.map((a) => escapeHtml(a.trait)).join(' and '),
  );

  const sectionHeadings = [
    'DEFINING STRENGTH',
    'CHARACTERISTIC EXPRESSION',
    'VALUE CONTRIBUTION',
    'POTENTIAL OVEREXTENSION',
  ];

  const formatArchetypeText = (text: string): string => {
    let formatted = escapeHtml(text);

    for (const heading of sectionHeadings) {
      const regex = new RegExp(`(^|\\s)${heading}(?=\\s|$)`, 'g');

      formatted = formatted.replace(
        regex,
        (_, prefix) => `${prefix}<br/><br/><b>${heading}</b><br/>`,
      );
    }

    // Bold the defining strength name.
    formatted = formatted.replace(
      /(<b>DEFINING STRENGTH<\/b><br\/>\s*)([A-Za-z]+)\s+/,
      (_, heading, trait) =>
      `${heading}<b>${trait}:</b> `,
    );

    // Bold the Work Archetype name at the start of its characteristic expression.
    formatted = formatted.replace(
      /(<b>CHARACTERISTIC EXPRESSION<\/b><br\/>\s*)(The [A-Za-z]+)/,
      '$1<b>$2</b>',
    );
    
    return formatted;
  };
  
  const paragraphsHtml = opts.archetypes
  .map((a, index) => {
    let formattedText = formatArchetypeText(a.text);

    const firstLineEnd = formattedText.indexOf('<br/>');

    const archetypeHeading = firstLineEnd >= 0
      ? formattedText.slice(0, firstLineEnd)
      : formattedText;

    let description = firstLineEnd >= 0
      ? formattedText.slice(firstLineEnd)
      : '';

    // Insert the introductory sentence beneath DEFINING STRENGTH.
    if (index === 0) {
      description = description.replace(
        '<b>DEFINING STRENGTH</b><br/>',
        `<b>DEFINING STRENGTH</b><br/>${intro}<br/><br/>`,
      );
    }

    return `
      <p>
        Your <b>Work Archetype</b> is: <b>${archetypeHeading}</b>
        ${description}
      </p>
    `;
  })
  .join('');
  
  return `
  <section class="page">
    ${pageHeader(opts.name, opts.page, opts.heading)}
    <div class="archetype">     
      ${paragraphsHtml}
    </div>   
  </section>`;
}

export type StrengthsPageCopy = {
  heading: string;
  /** The "how to read" explanation printed under the table. */
  note: string;
  descriptions: Record<string, string>;
};

/** Page 6: the 12 ranked strengths, their categories and descriptions. */
export function rankedStrengthsPage(opts: {
  name: string;
  page: number;
  orderedTraits: string[];
  ranks: Record<string, number>;
  copy: StrengthsPageCopy;
  /** Extra HTML appended after the table (e.g. the Career Matches upsell). */
  after?: string;
}): { html: string; rows: RankRow[] } {
  const rows = buildRows(opts.orderedTraits, opts.ranks);
  const table = rowsHtml(
    rows,
    (row) => `<td>${opts.copy.descriptions[row.trait] ?? ''}</td>`,
  );
  const html = `
  <section class="page">
    ${pageHeader(opts.name, opts.page, opts.copy.heading)}
    <table class="results">
      <thead><tr><th>Rank</th><th>Category</th><th>SSM Strength®</th><th>Description</th></tr></thead>
      <tbody>${table}</tbody>
    </table>
    <div class="info">${richText(opts.copy.note)}</div>
    ${opts.after ?? ''}
  </section>`;
  return { html, rows };
}

/** The document wrapper: shared CSS plus whatever styles the report adds. */
export function reportDocument(reportCss: string, body: string): string {
  return `<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>${BASE_CSS}${SHELL_CSS}${reportCss}</style></head>
<body>${body}
</body></html>`;
}
