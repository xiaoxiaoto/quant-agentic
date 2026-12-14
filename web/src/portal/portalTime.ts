const BJT_LOCALE = "zh-CN";
const BJT_TIME_ZONE = "Asia/Shanghai";

/** 北京时间格式化通用选项。 */
export interface BjtFormatOptions {
  /** 空值或非法时间字符串时的兜底文案；未传时空值返回 "—"，非法非空字符串保留原值。 */
  fallback?: string;
  /** 是否在结果末尾附加 " BJT" 时区后缀，默认 false。 */
  withSuffix?: boolean;
}

/** 仅时间（时分或时分秒）格式化选项。 */
export interface BjtTimeFormatOptions extends BjtFormatOptions {
  /** 是否包含秒，默认 true（HH:mm:ss）；false 时输出 HH:mm。 */
  includeSeconds?: boolean;
}

/** 含日期的北京时间格式化选项。 */
export interface BjtDateFormatOptions extends BjtFormatOptions {
  /** 是否将日期分隔符 "/" 替换为 "."，默认 false。 */
  dotSeparator?: boolean;
}

/** 完整日期时间格式化选项。 */
export interface BjtDateTimeFormatOptions extends BjtDateFormatOptions {
  /** 是否对年月日时分秒统一补零，默认 false（保持 zh-CN 默认格式）。 */
  padFields?: boolean;
}

function parseIsoDate(iso: string | null | undefined): Date | null {
  if (!iso) return null;
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? null : date;
}

function resolveFallback(iso: string | null | undefined, fallback?: string): string {
  if (fallback !== undefined) return fallback;
  return iso || "—";
}

function finalizeText(text: string, withSuffix?: boolean, dotSeparator?: boolean): string {
  const normalized = dotSeparator ? text.replaceAll("/", ".") : text;
  return withSuffix ? `${normalized} BJT` : normalized;
}

/** 将 ISO 时间格式化为北京时间时分秒或时分（HH:mm:ss / HH:mm）。 */
export function formatBjtTime(
  iso: string | null | undefined,
  options: BjtTimeFormatOptions = {}
): string {
  const date = parseIsoDate(iso);
  if (!date) return resolveFallback(iso, options.fallback);
  const { includeSeconds = true, withSuffix = false } = options;
  const text = date.toLocaleTimeString(BJT_LOCALE, {
    timeZone: BJT_TIME_ZONE,
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    ...(includeSeconds ? { second: "2-digit" } : {}),
  });
  return finalizeText(text, withSuffix);
}

/** 将 ISO 时间格式化为北京时间完整日期时间。 */
export function formatBjtDateTime(
  iso: string | null | undefined,
  options: BjtDateTimeFormatOptions = {}
): string {
  const date = parseIsoDate(iso);
  if (!date) return resolveFallback(iso, options.fallback);
  const { padFields = false, dotSeparator = false, withSuffix = false } = options;
  const formatOptions: Intl.DateTimeFormatOptions = padFields
    ? {
        timeZone: BJT_TIME_ZONE,
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        hour12: false,
      }
    : {
        timeZone: BJT_TIME_ZONE,
        hour12: false,
      };
  const text = date.toLocaleString(BJT_LOCALE, formatOptions);
  return finalizeText(text, withSuffix, dotSeparator);
}

/** 将 ISO 时间格式化为北京时间月日时分（MM/DD HH:mm 或 MM.DD HH:mm）。 */
export function formatBjtMonthDayTime(
  iso: string | null | undefined,
  options: BjtDateFormatOptions = {}
): string {
  const date = parseIsoDate(iso);
  if (!date) return resolveFallback(iso, options.fallback);
  const { dotSeparator = false, withSuffix = false } = options;
  const text = date.toLocaleString(BJT_LOCALE, {
    timeZone: BJT_TIME_ZONE,
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
  return finalizeText(text, withSuffix, dotSeparator);
}

/** 将 ISO 时间格式化为北京时间月日（MM/DD 或 MM.DD）。 */
export function formatBjtMonthDay(
  iso: string | null | undefined,
  options: BjtDateFormatOptions = {}
): string {
  const date = parseIsoDate(iso);
  if (!date) return resolveFallback(iso, options.fallback);
  const { dotSeparator = false, withSuffix = false } = options;
  const text = date.toLocaleDateString(BJT_LOCALE, {
    timeZone: BJT_TIME_ZONE,
    month: "2-digit",
    day: "2-digit",
  });
  return finalizeText(text, withSuffix, dotSeparator);
}

/** 获取当前北京时间的自然日字符串（YYYY-MM-DD）。 */
export function getBjtTodayDateString(now: Date = new Date()): string {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: BJT_TIME_ZONE,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).formatToParts(now);
  const year = parts.find((p) => p.type === "year")?.value ?? "1970";
  const month = parts.find((p) => p.type === "month")?.value ?? "01";
  const day = parts.find((p) => p.type === "day")?.value ?? "01";
  return `${year}-${month}-${day}`;
}
