const ZONED_TIMESTAMP = /^(\d{4})-(\d{2})-(\d{2})T(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)$/;
export const ZONED_TIMESTAMP_EXAMPLE = "2026-01-01T09:00:00+08:00";

export function parseZonedTimestamp(value: string): number | null {
  const parts = ZONED_TIMESTAMP.exec(value);
  if (!parts) return null;

  const [, year, month, day] = parts;
  const calendarDate = new Date(0);
  calendarDate.setUTCFullYear(Number(year), Number(month) - 1, Number(day));
  if (calendarDate.getUTCMonth() + 1 !== Number(month) || calendarDate.getUTCDate() !== Number(day)) return null;

  const timestamp = Date.parse(value);
  return Number.isFinite(timestamp) ? timestamp : null;
}
