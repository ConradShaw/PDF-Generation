/** The Work Archetypes Matrix (cognitive x temporal preferences), shared by the reports that print it. */
export function archetypesMatrixHtml(): string {
  return `
    <table class="matrix">
      <tr><td colspan="5">Work Archetypes Matrix</td></tr>
      <tr><td colspan="2" rowspan="2">Work Archetypes</td><td colspan="3">Temporal Preferences</td></tr>
      <tr><td>Past Reflection</td><td>Present Engagement</td><td>Future Anticipation</td></tr>
      <tr><td rowspan="4">Cognitive Preferences</td><td>Intuition</td><td class="cell-rose">Forecaster -<br>Envisions</td><td class="cell-rose">Champion -<br>Inspires</td><td class="cell-rose">Catalyst -<br>Activates</td></tr>
      <tr><td>Thinking</td><td class="cell-rose">Explorer -<br>Discovers</td><td class="cell-rose">Innovator -<br>Challenges</td><td class="cell-rose">Diplomat -<br>Facilitates</td></tr>
      <tr><td>Feeling</td><td class="cell-rose">Confidant -<br>Relates</td><td class="cell-rose">Dynamo -<br>Persists</td><td class="cell-rose">Steward -<br>Safeguards</td></tr>
      <tr><td>Sensing</td><td class="cell-rose">Analyst -<br>Examines</td><td class="cell-rose">Realist -<br>Solves</td><td class="cell-rose">Achiever -<br>Delivers</td></tr>
    </table>`;
}
