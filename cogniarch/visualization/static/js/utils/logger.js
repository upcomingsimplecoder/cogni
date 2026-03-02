/**
 * utils/logger.js
 * Conditional logger — debug messages only shown when COGNIARCH_DEBUG is set.
 * Errors and warnings always shown.
 */
export const Logger = {
  debug: (...args) => { if (window.COGNIARCH_DEBUG) console.log('[cogniarch]', ...args); },
  info: (...args) => { if (window.COGNIARCH_DEBUG) console.log('[cogniarch]', ...args); },
  warn: (...args) => console.warn('[cogniarch]', ...args),
  error: (...args) => console.error('[cogniarch]', ...args),
};
