import { archetypeName } from '../careers/data.js';
import { escapeHtml } from '../html.js';
import { ARCHETYPE_GRID, ORIENTATIONS, type ArchetypeCounts } from '../scoring/teamArchetypes.js';

/** Accent (dots and bars) and the RGB each row's cells are tinted with; more members = a stronger tint. */
const ROW_COLORS: Record<string, { accent: string; rgb: string }> = {
  Intuition: { accent: '#a9762f', rgb: '196,145,70' },
  Thinking: { accent: '#2f5c8f', rgb: '70,114,168' },
  Feeling: { accent: '#b04a3f', rgb: '201,112,104' },
  Sensing: { accent: '#5f6b33', rgb: '142,152,104' },
};
const MIN_TINT = 0.18;
const MAX_TINT = 0.62;

export const TEAM_ARCHETYPES_CSS = `
  table.arch { width: 100%; border-collapse: collapse; table-layout: fixed; border: 1px solid #d5d3cb; color: #22262b; }
  table.arch th, table.arch td { border: 1px solid #e0ded6; text-align: left; vertical-align: middle; padding: 0 12px; }
  table.arch thead th { background: #f4f3ef; height: 38px; font-size: 10.5px; color: #4a4f55; }
  table.arch tbody td, table.arch tbody th { height: 104px; }
  table.arch tfoot td, table.arch tfoot th { background: #f4f3ef; height: 62px; }
  .arch .num { font-family: 'Liberation Serif', 'Times New Roman', serif; font-weight: bold; }
  .arch .fn { font-family: 'Liberation Serif', 'Times New Roman', serif; font-size: 14px; white-space: nowrap; }
  .arch .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 8px; vertical-align: middle; }
  .arch .name { font-size: 11.5px; color: #3d4248; margin-bottom: 12px; }
  .arch .cell .num { font-size: 26px; line-height: 1; }
  .arch .none .name, .arch .none .num { color: #8b8f94; }
  .arch .total .num { font-size: 18px; }
  .arch .pct { font-size: 10.5px; color: #5b6067; margin-left: 5px; }
  .arch .bar { height: 5px; border-radius: 3px; background: #e5e4dd; margin-top: 7px; overflow: hidden; }
  .arch .bar div { height: 100%; border-radius: 3px; }
  .arch .foot { font-size: 10.5px; color: #4a4f55; }
`;

/** Whole numbers print plain; a share from a tied #1 prints to one decimal (0.5, 1.3). */
const formatCount = (n: number): string => (Math.abs(n - Math.round(n)) < 1e-9 ? String(Math.round(n)) : n.toFixed(1));

export function teamArchetypesHtml({ counts, members }: ArchetypeCounts): string {
  const at = (trait: string) => counts[trait] ?? 0;
  const sum = (traits: readonly string[]) => traits.reduce((s, t) => s + at(t), 0);
  const largest = Math.max(...ARCHETYPE_GRID.flatMap((r) => r.traits.map(at)));
  const share = (n: number) => (members ? (n / members) * 100 : 0);
  const total = (n: number, color: string) =>
    `<span class="num">${formatCount(n)}</span><span class="pct">${Math.round(share(n))}%</span>
     <div class="bar"><div style="width:${share(n).toFixed(1)}%;background:${color}"></div></div>`;

  const body = ARCHETYPE_GRID.map(({ fn, traits }) => {
    const { accent, rgb } = ROW_COLORS[fn];
    const cells = traits
      .map((trait) => {
        const n = at(trait);
        const tint = n > 0 ? MIN_TINT + (MAX_TINT - MIN_TINT) * (n / largest) : 0;
        return `<td class="cell${n > 0 ? '' : ' none'}" style="background:rgba(${rgb},${tint.toFixed(2)})">
          <div class="name">${escapeHtml(archetypeName(trait))}s</div><div class="num">${formatCount(n)}</div></td>`;
      })
      .join('');
    return `<tr><th class="fn"><span class="dot" style="background:${accent}"></span>${fn}</th>${cells}<td class="total">${total(sum(traits), accent)}</td></tr>`;
  }).join('');

  const columns = ORIENTATIONS.map((_, i) => `<td class="total">${total(sum(ARCHETYPE_GRID.map((r) => r.traits[i])), '#5b5e63')}</td>`).join('');

  return `<table class="arch">
    <colgroup><col style="width:17%"><col style="width:21.5%"><col style="width:21.5%"><col style="width:21.5%"><col style="width:18.5%"></colgroup>
    <thead><tr><th></th>${ORIENTATIONS.map((o) => `<th>${o}</th>`).join('')}<th>Temporal Preference total</th></tr></thead>
    <tbody>${body}</tbody>
    <tfoot><tr><th class="foot">Cognitive Preference total</th>${columns}<td class="total"><span class="num">${members}</span><span class="pct">100%</span></td></tr></tfoot>
  </table>`;
}
