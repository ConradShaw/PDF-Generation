/**
 * Tunable constants for career matching. Owner assumptions to confirm are marked ASSUMPTION;
 * every value lives here so a change never touches the algorithm.
 */

/** Owner spec: the final list shows the top 25 occupations. */
export const FINAL_LIST_SIZE = 25;

/** Stars run 1 to 5 (Role Fit quintiles). */
export const STAR_LEVELS = 5;

/** Holland codes, in the order the O*NET Interest Profiler reports them. */
export const RIASEC_AREAS = ['R', 'I', 'A', 'S', 'E', 'C'] as const;

/** O*NET Work Styles Impact runs -3..3; negative impact means the style is not wanted, so it counts as 0. */
export const WORK_STYLE_IMPACT_MAX = 3;
