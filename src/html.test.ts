import { describe, it, expect } from 'vitest';
import { escapeHtml, richText } from './html.js';

describe('escapeHtml', () => {
  it('escapes all four characters that can break out of HTML text or a quoted attribute', () => {
    expect(escapeHtml('<a href="x">&</a>')).toBe('&lt;a href=&quot;x&quot;&gt;&amp;&lt;/a&gt;');
  });

  it('escapes ampersands first, so existing entities are shown literally, not decoded or double-encoded wrongly', () => {
    expect(escapeHtml('&lt;')).toBe('&amp;lt;');
  });

  it('leaves ordinary text, accents and apostrophes untouched', () => {
    expect(escapeHtml("Zoë's plan")).toBe("Zoë's plan");
  });
});

describe('richText', () => {
  it('turns a **lead-in** into bold, so report copy can emphasise a phrase', () => {
    expect(richText('It measures **personality** rather than ability.')).toBe(
      'It measures <b>personality</b> rather than ability.',
    );
  });

  it('escapes first, so copy can never inject markup or a script through the bold markers', () => {
    expect(richText('**<script>alert(1)</script>**')).toBe(
      '<b>&lt;script&gt;alert(1)&lt;/script&gt;</b>',
    );
    expect(richText('<img src=x onerror=y>')).not.toContain('<img');
  });

  it('leaves an unmatched marker as literal asterisks rather than opening a tag that never closes', () => {
    expect(richText('**unclosed')).toBe('**unclosed');
    expect(richText('2 * 3 * 4')).toBe('2 * 3 * 4');
  });

  it('bolds every marked phrase in a paragraph, not just the first', () => {
    expect(richText('**A** then **B**')).toBe('<b>A</b> then <b>B</b>');
  });
});
