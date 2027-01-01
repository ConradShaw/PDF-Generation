import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { ladderBundle } from '../../tests/fixtures/bundle.js';
import { TRAITS } from '../scoring/traits.js';
import { archetypeFor } from '../careers/data.js';

vi.mock('../supabase.js', () => ({
  fetchAssessmentData: vi.fn(),
  fetchCompanyById: vi.fn(),
  updateAssessmentStatus: vi.fn(),
  uploadPdfToStorage: vi.fn(),
  getSupabase: vi.fn(),
}));
vi.mock('../pdf/render.js', () => ({ htmlToPdf: vi.fn(async () => Buffer.from('%PDF-fake')) }));
vi.mock('../email.js', () => ({
  sendIndividualReportEmail: vi.fn(),
  sendProfileReportEmail: vi.fn(),
  sendRoleFitCandidateEmail: vi.fn(),
}));
vi.mock('../queue/queues.js', () => ({ enqueueTeamReport: vi.fn() }));
// Keep the real data, but make the production guard observable and controllable.
vi.mock('../careers/data.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../careers/data.js')>()),
  assertOwnerDataReady: vi.fn(),
}));

import { env } from '../env.js';
import * as db from '../supabase.js';
import { htmlToPdf } from '../pdf/render.js';
import { sendIndividualReportEmail, sendProfileReportEmail, sendRoleFitCandidateEmail } from '../email.js';
import { assertOwnerDataReady } from '../careers/data.js';
import { processIndividualReport } from './individualReport.js';

const finalStatus = () => vi.mocked(db.updateAssessmentStatus).mock.calls.at(-1)?.[1];

beforeEach(() => {
  vi.clearAllMocks();
  // checkAndEnqueueTeamReport reads the company/members; a null company makes it stop early, which
  // is all these report tests need (the Role Fit job itself is covered by roleFitReport.test.ts).
  const chain: Record<string, unknown> = {};
  const builder: unknown = new Proxy(chain, {
    get: (_t, prop: string) =>
      prop === 'then'
        ? (resolve: (v: unknown) => unknown) => Promise.resolve({ data: null, error: null }).then(resolve)
        : prop === 'single'
          ? () => Promise.resolve({ data: null, error: null })
          : () => builder,
  });
  vi.mocked(db.getSupabase).mockReturnValue({ from: () => builder } as never);
});
afterEach(() => {
  env.isProduction = false;
});

/** The archetype's heading line, e.g. "The Confidant  —  Relates.": the page lays the rest of the text out in sections. */
const archetypeHeading = (t: string) => archetypeFor(t).split('\n')[0].trim();

describe('processIndividualReport: free Strength Profile', () => {
  beforeEach(() => {
    vi.mocked(db.fetchAssessmentData).mockResolvedValue(ladderBundle({ assessment_type: 'strength_profile' }));
  });

  it('renders the short profile and emails it with a link to unlock Career Matches for this assessment', async () => {
    await processIndividualReport('assess-1');

    const html = vi.mocked(htmlToPdf).mock.calls[0][0];
    expect(html).toContain('Strength Profile');
    expect(html).toContain('Your Work Archetype');
    expect(html).not.toContain('Mapping to O*NET'); // the full paid-report pages are not included
    expect(sendProfileReportEmail).toHaveBeenCalledWith(
      'ada@example.com',
      'Ada',
      expect.any(Buffer),
      expect.stringContaining('Strength_Profile'),
      `${env.appUrl}/career-match/unlock?assessment=assess-1`,
    );
    expect(sendIndividualReportEmail).not.toHaveBeenCalled();
    expect(finalStatus()).toBe('completed');
  });

  it('shows the archetype of the #1 ranked strength only, not of any other strength', async () => {
    const order = ['Empathy', ...TRAITS.filter((t) => t !== 'Empathy')]; // #1 is deliberately not TRAITS[0]
    vi.mocked(db.fetchAssessmentData).mockResolvedValue(ladderBundle({ assessment_type: 'strength_profile' }, undefined, order));

    await processIndividualReport('assess-1');

    const html = vi.mocked(htmlToPdf).mock.calls[0][0];
    expect(html).toContain(archetypeHeading('Empathy'));
    for (const t of TRAITS.filter((t) => t !== 'Empathy')) {
      expect(html).not.toContain(archetypeHeading(t));
    }
  });

  it('refuses to email when the owner data guard refuses, and marks the assessment failed', async () => {
    vi.mocked(assertOwnerDataReady).mockImplementationOnce(() => {
      throw new Error('Refusing to send report with placeholder owner data');
    });
    await expect(processIndividualReport('assess-1')).rejects.toThrow(/placeholder/i);
    expect(finalStatus()).toBe('failed');
    expect(sendProfileReportEmail).not.toHaveBeenCalled();
  });
});

describe('processIndividualReport: free profile with a tie for first', () => {
  it('shows the archetype of every strength tied for #1 and of no other strength', async () => {
    // Top three form a cycle (A beats B, B beats C, C beats A), so they share rank 2 and tie for first.
    vi.mocked(db.fetchAssessmentData).mockResolvedValue(
      ladderBundle({ assessment_type: 'strength_profile' }, undefined, TRAITS, true),
    );

    await processIndividualReport('assess-1');

    const html = vi.mocked(htmlToPdf).mock.calls[0][0];
    for (const t of TRAITS.slice(0, 3)) expect(html).toContain(archetypeHeading(t));
    for (const t of TRAITS.slice(3)) expect(html).not.toContain(archetypeHeading(t));
    expect(html).toContain('tied');
  });
});

describe('processIndividualReport: paid individual assessment', () => {
  beforeEach(() => {
    vi.mocked(db.fetchAssessmentData).mockResolvedValue(ladderBundle({ assessment_type: 'participants' }));
  });

  it('is unchanged: full report, individual email, no unlock upsell, and no owner-data guard', async () => {
    await processIndividualReport('assess-1');
    expect(assertOwnerDataReady).not.toHaveBeenCalled(); // the guard applies only to the free profile's owner data

    const html = vi.mocked(htmlToPdf).mock.calls[0][0];
    expect(html).toContain('Mapping to O*NET');
    expect(html).not.toContain('Unlock Your Career Matches');
    expect(sendIndividualReportEmail).toHaveBeenCalled();
    expect(sendProfileReportEmail).not.toHaveBeenCalled();
    expect(finalStatus()).toBe('completed');
  });
});

describe('processIndividualReport: the free Strength Profile route', () => {
  it('renders the profile and emails it, and completes', async () => {
    vi.mocked(db.fetchAssessmentData).mockResolvedValue(ladderBundle({ assessment_type: 'strength_profile' }));

    await processIndividualReport('assess-1');

    const html = vi.mocked(htmlToPdf).mock.calls[0][0];
    expect(html).toContain('Strength Profile');
    expect(html).toContain('Your Work Archetype');
    expect(sendProfileReportEmail).toHaveBeenCalled();
    expect(sendIndividualReportEmail).not.toHaveBeenCalled();
  });
});

describe('processIndividualReport: a Role Fit candidate', () => {
  beforeEach(() => {
    // The candidate paid with the buyer's coupon, so the assessment carries the company.
    vi.mocked(db.fetchAssessmentData).mockResolvedValue(
      ladderBundle({ assessment_type: 'participants', company_id: 'co1' }),
    );
    vi.mocked(db.fetchCompanyById).mockResolvedValue({
      id: 'co1',
      company_name: 'Acme Pty Ltd',
      team_name: 'Sales',
      contact_email: 'buyer@acme.test',
      team_size: 2,
      report_kind: 'role_fit',
      target_occupation_code: '11-1011.00',
      team_pdf_url: null,
    });
  });

  it('gets the Strength Profile report, not the full individual report (UAT v6)', async () => {
    await processIndividualReport('assess-1');

    const html = vi.mocked(htmlToPdf).mock.calls[0][0];
    expect(html).toContain('Your Work Archetype');
    expect(html).not.toContain('Mapping to O*NET');
    expect(sendProfileReportEmail).not.toHaveBeenCalled();
    expect(sendIndividualReportEmail).not.toHaveBeenCalled();
  });

  it('gets the Role Fit named email, with the Career Matches upgrade link', async () => {
    await processIndividualReport('assess-1');

    expect(sendRoleFitCandidateEmail).toHaveBeenCalledWith(
      'ada@example.com',
      'Ada',
      expect.any(Buffer),
      expect.stringContaining('Strength_Profile'),
      `${env.appUrl}/career-match/unlock?assessment=assess-1`,
    );
  });

  it('still checks the owner-data guard, because the profile now uses the archetype text', async () => {
    await processIndividualReport('assess-1');
    expect(assertOwnerDataReady).toHaveBeenCalled();
  });
});

describe('processIndividualReport: psychometric research participants', () => {
  it('makes no report and sends no email of any kind, but still records the response as completed (UAT 1 Jan 2027)', async () => {
    vi.mocked(db.fetchAssessmentData).mockResolvedValue(ladderBundle({ assessment_type: 'psychometrics' }));
    expect(await processIndividualReport('assess-1')).toEqual({ pdfUrl: null });
    expect(htmlToPdf).not.toHaveBeenCalled();
    expect(db.uploadPdfToStorage).not.toHaveBeenCalled();
    for (const send of [sendProfileReportEmail, sendIndividualReportEmail, sendRoleFitCandidateEmail]) expect(send).not.toHaveBeenCalled();
    expect(finalStatus()).toBe('completed');
  });
});

describe('processIndividualReport: the participant chose between strengths tied for #1', () => {
  it('shows only the chosen Work Archetype, and no tie', async () => {
    vi.mocked(db.fetchAssessmentData).mockResolvedValue(
      ladderBundle({ assessment_type: 'strength_profile' }, { name: 'Ada Lovelace', email: 'ada@example.com', topStrengthChoice: TRAITS[1] }, TRAITS, true),
    );
    await processIndividualReport('assess-1');
    const html = vi.mocked(htmlToPdf).mock.calls[0][0];
    expect(html).toContain(archetypeHeading(TRAITS[1]));
    expect(html).not.toContain(archetypeHeading(TRAITS[0]));
    expect(html).not.toContain('tied');
  });
});
