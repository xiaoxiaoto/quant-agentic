import { describe, expect, it } from "vitest";
import { replaceEqualDeep } from "../api/structuralSharing";

describe("replaceEqualDeep 结构共享", () => {
  it("内容完全等价的对象与数组复用旧引用", () => {
    const prev = {
      status: "ok",
      items: [
        { code: "CMBC-JCJ", price: 798.5 },
        { code: "SGE-Au99.99", price: 799.2 },
      ],
    };
    const next = {
      status: "ok",
      items: [
        { code: "CMBC-JCJ", price: 798.5 },
        { code: "SGE-Au99.99", price: 799.2 },
      ],
    };

    const merged = replaceEqualDeep(prev, next);
    expect(merged).toBe(prev);
    expect(merged.items).toBe(prev.items);
  });

  it("局部字段更新时仅替换变化路径，未变化子树保持旧引用", () => {
    const prev = {
      meta: { source: "jd", count: 2 },
      items: [
        { code: "CMBC-JCJ", price: 798.5 },
        { code: "SGE-Au99.99", price: 799.2 },
      ],
    };
    const next = {
      meta: { source: "jd", count: 2 },
      items: [
        { code: "CMBC-JCJ", price: 800.1 },
        { code: "SGE-Au99.99", price: 799.2 },
      ],
    };

    const merged = replaceEqualDeep(prev, next);
    expect(merged).not.toBe(prev);
    expect(merged.meta).toBe(prev.meta);
    expect(merged.items[0]).not.toBe(prev.items[0]);
    expect(merged.items[0].price).toBe(800.1);
    expect(merged.items[1]).toBe(prev.items[1]);
  });
});
