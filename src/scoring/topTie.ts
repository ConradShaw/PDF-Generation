import { strengthDefinition } from '../careers/data.js';
import { fetchQuestionBank } from '../supabase.js';
import { buildSurveyResultsFromDb } from './fromAnswers.js';
import { unresolvedTopTie } from './tieBreaker.js';

export type TiedStrength = { strength: string; definition: string };

/** For answers not yet submitted: the 3 or more strengths the participant must choose between, or none. */
export async function findTopTie(answers: Record<string, string>): Promise<TiedStrength[]> {
  const { questions, options } = await fetchQuestionBank();
  // Without the questions nothing can be scored, and every strength would look tied on zero wins.
  if (!questions.length || !options.length) throw new Error('Question bank unavailable');
  if (questions.some((q) => !answers[String(q.id)])) throw new Error('All questions must be answered');
  return unresolvedTopTie(buildSurveyResultsFromDb(answers, questions, options)).map((strength) => ({
    strength,
    definition: strengthDefinition(strength),
  }));
}
