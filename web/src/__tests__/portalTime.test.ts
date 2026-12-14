import { describe, expect, it } from "vitest";
import {
  formatBjtDateTime,
  formatBjtMonthDay,
  formatBjtMonthDayTime,
  formatBjtTime,
} from "../portal/portalTime";

const SAMPLE_ISO = "2026-04-02T01:05:09Z"; // 对应北京时间 2026-04-02 09:05:09

describe("portalTime 北京时间格式化工具", () => {
  it("formatBjtTime 支持时分秒、时分、后缀与显式兜底", () => {
    expect(formatBjtTime(SAMPLE_ISO)).toBe("09:05:09");
    expect(formatBjtTime(SAMPLE_ISO, { withSuffix: true })).toBe("09:05:09 BJT");
    expect(formatBjtTime(SAMPLE_ISO, { includeSeconds: false, withSuffix: true })).toBe("09:05 BJT");
    expect(formatBjtTime(null, { fallback: "缺源时间" })).toBe("缺源时间");
    expect(formatBjtTime("invalid-iso", { fallback: "—" })).toBe("—");
    expect(formatBjtTime("invalid-iso")).toBe("invalid-iso");
    expect(formatBjtTime(undefined)).toBe("—");
  });

  it("formatBjtMonthDayTime 与 formatBjtMonthDay 支持分隔符、后缀与兜底", () => {
    expect(formatBjtMonthDayTime(SAMPLE_ISO)).toBe("04/02 09:05");
    expect(formatBjtMonthDayTime(SAMPLE_ISO, { withSuffix: true })).toBe("04/02 09:05 BJT");
    expect(formatBjtMonthDayTime(SAMPLE_ISO, { dotSeparator: true })).toBe("04.02 09:05");
    expect(formatBjtMonthDayTime(null, { fallback: "未授权" })).toBe("未授权");
    expect(formatBjtMonthDay(SAMPLE_ISO, { dotSeparator: true })).toBe("04.02");
    expect(formatBjtMonthDay("bad-date")).toBe("bad-date");
  });

  it("formatBjtDateTime 支持补零与点分隔后缀格式", () => {
    expect(
      formatBjtDateTime(SAMPLE_ISO, {
        padFields: true,
        dotSeparator: true,
        withSuffix: true,
      })
    ).toBe("2026.04.02 09:05:09 BJT");
    expect(formatBjtDateTime(null, { fallback: "" })).toBe("");
    expect(formatBjtDateTime(undefined)).toBe("—");
  });
});
