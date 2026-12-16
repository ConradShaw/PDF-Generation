/**
 * PROD v TEST parity, step 1 (TEST side). For every completed assessment in the database, exports the raw
 * answers plus the question/option set, and the SSM profile the TypeScript service (TEST) computes from them.
 * Step 2 (compare_with_prod.py) runs the Python service's code from the `main` branch (PROD) on the same
 * answers and compares the two profiles strength by strength.
 *
 * Usage (from PDF-Generation, with SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY in .env):
 *   npx tsx scripts/parity/export-test-ranks.ts <out.json>
 * The output holds assessment ids and answers only, no names or emails.
 */
import { writeFileSync } from 'node:fs';
import { getSupabase } from '../../src/supabase.js';
import { buildSurveyResultsFromDb } from '../../src/scoring/fromAnswers.js';
import { rankTraits } from '../../src/scoring/tieBreaker.js';

const out = process.argv[2];
if (!out) throw new Error('usage: export-test-ranks.ts <out.json>');

const sb = getSupabase();

async function all<T>(build: (from: number, to: number) => PromiseLike<{ data: T[] | null; error: unknown }>): Promise<T[]> {
  const rows: T[] = [];
  for (let from = 0; ; from += 1000) {
    const { data, error } = await build(from, from + 999);
    if (error) throw error;
    rows.push(...(data ?? []));
    if (!data || data.length < 1000) return rows;
  }
}

const questions = await all<{ id: number; question: string; type: string }>((f, t) =>
  sb.from('assessment_questions').select('id, question, type').order('id').range(f, t));
const options = await all<{ id: string; question_id: number; option_text: string; construct: string }>((f, t) =>
  sb.from('assessment_question_options').select('id, question_id, option_text, construct').order('question_id').order('id').range(f, t));
const assessments = await all<{ id: string; assessment_type: string; created_at: string }>((f, t) =>
  sb.from('assessments').select('id, assessment_type, created_at').eq('status', 'completed').order('created_at').range(f, t));

const records = [];
for (const a of assessments) {
  const answerRows = await all<{ question_id: number; option_id: string }>((f, t) =>
    sb.from('assessment_answers').select('question_id, option_id').eq('assessment_id', a.id).order('question_id').range(f, t));
  const answers = Object.fromEntries(answerRows.map((r) => [String(r.question_id), r.option_id]));
  const { ordered, ranks } = rankTraits(buildSurveyResultsFromDb(answers, questions, options));
  records.push({ id: a.id, type: a.assessment_type, created_at: a.created_at, answered: answerRows.length, answers, test: { ordered, ranks } });
}

writeFileSync(out, JSON.stringify({ exported_at: new Date().toISOString(), questions, options, assessments: records }));
console.log(`exported ${records.length} completed assessments to ${out}`);
