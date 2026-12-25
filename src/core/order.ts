/**
 * Order two strings by UTF-16 code unit, as `Array.prototype.sort` does by
 * default. `localeCompare` depends on the reader's locale, and results of the
 * analysis must not.
 */
export const compareText = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);
