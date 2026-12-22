/**
 * Build data/onet-occupations.json from the public O*NET database CSVs.
 * Usage: tsx scripts/import-onet.ts <dir-with-work_styles.csv-and-career_interest_types.csv> <db-version-label>
 * Download: https://www.onetcenter.org/database.html (CSV format).
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { buildOccupations, parseCsv } from '../src/careers/onetImport.js';
import type { Occupation } from '../src/careers/types.js';
import previous from '../data/onet-occupations.json' with { type: 'json' };
import mapping from '../data/ssm-mapping.json' with { type: 'json' };

const [dir, version] = process.argv.slice(2);
if (!dir || !version) {
  console.error('usage: tsx scripts/import-onet.ts <csv-dir> <db-version-label, e.g. "31.0">');
  process.exit(1);
}

const read = (f: string) => parseCsv(readFileSync(join(dir, f), 'utf8'));
const workStyles = read('work_styles.csv');
const interests = read('career_interest_types.csv');
const occupations = buildOccupations(workStyles, interests, mapping.strengthToWorkStyle);

const before = new Map((previous.occupations as Occupation[]).map((o) => [o.code, o]));
const after = new Set(occupations.map((o) => o.code));
const added = occupations.filter((o) => !before.has(o.code)).map((o) => o.title);
const removed = [...before.values()].filter((o) => !after.has(o.code)).map((o) => o.title);
const reranked = occupations.filter((o) => before.has(o.code) && JSON.stringify(before.get(o.code)!.ranks) !== JSON.stringify(o.ranks));
// A half-downloaded or re-laid-out file must not quietly shrink the list customers choose from.
if (occupations.length < before.size * 0.9) {
  console.error(`Refusing to write: only ${occupations.length} occupations, the current file has ${before.size}`);
  process.exit(1);
}

const out = {
  source: `O*NET ${version} Database by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). Used under the CC BY 4.0 license. O*NET is a trademark of USDOL/ETA.`,
  occupations,
};
writeFileSync(new URL('../data/onet-occupations.json', import.meta.url), JSON.stringify(out));
console.log(`Wrote ${occupations.length} occupations (of ${new Set(workStyles.map((r) => r['O*NET-SOC Code'])).size} with work styles, ${new Set(interests.map((r) => r['O*NET-SOC Code'])).size} with interests)`);
console.log(`Added ${added.length}: ${added.join(', ') || 'none'}`);
console.log(`Removed ${removed.length}: ${removed.join(', ') || 'none'}`);
console.log(`Strength ranking changed for ${reranked.length} occupations`);
