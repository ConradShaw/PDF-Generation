import { buildSurveyResultsFromDb, type OptionRow, type QuestionRow } from './fromAnswers.js';
import { rankTraits } from './tieBreaker.js';

/**
 * The final ranks of a stored assessment. Every report must rank through here, so that a participant's choice
 * between strengths tied for #1 (saved by the website as demographics.topStrengthChoice) counts the same in the
 * Strength Profile, Career Matches, Team Dynamics and Role Fit reports.
 */
export function rankAssessment(data: {
  answers: Record<string, string>;
  questions: QuestionRow[];
  options: OptionRow[];
  demographics?: Record<string, unknown> | null;
}) {
  const choice = data.demographics?.topStrengthChoice;
  return rankTraits(
    buildSurveyResultsFromDb(data.answers, data.questions, data.options),
    typeof choice === 'string' ? choice : undefined,
  );
}
