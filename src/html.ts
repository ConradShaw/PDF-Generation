/** Escape text for safe insertion into HTML (element content or a quoted attribute). */
export function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/**
 * Copy text with inline emphasis, safe to insert as HTML. The wording files carry `**lead-in**`
 * markers instead of raw HTML so a report can bold a phrase without letting the copy embed tags:
 * every character is escaped first, then only the balanced `**...**` pairs become `<b>`. An
 * unbalanced marker is left as literal asterisks rather than opening a tag that never closes.
 */
export function richText(s: string): string {
  return escapeHtml(s).replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
}
