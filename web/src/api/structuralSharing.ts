/**
 * 结构共享（Structural Sharing）：递归比较新旧 JSON 兼容数据，
 * 对内容未变化的子树复用旧引用，避免轮询返回等价数据时触发无效重渲染。
 */
function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

export function replaceEqualDeep<T>(prev: unknown, next: T): T {
  if (Object.is(prev, next)) return prev as T;

  if (Array.isArray(prev) && Array.isArray(next)) {
    const nextLength = next.length;
    const prevLength = prev.length;
    const result = new Array<unknown>(nextLength);
    let sameCount = 0;

    for (let i = 0; i < nextLength; i += 1) {
      const prevItem = i < prevLength ? prev[i] : undefined;
      const sharedItem = replaceEqualDeep(prevItem, next[i]);
      result[i] = sharedItem;
      if (i < prevLength && Object.is(sharedItem, prevItem)) {
        sameCount += 1;
      }
    }

    if (prevLength === nextLength && sameCount === nextLength) {
      return prev as unknown as T;
    }
    return result as unknown as T;
  }

  if (isPlainObject(prev) && isPlainObject(next)) {
    const prevKeys = Object.keys(prev);
    const nextKeys = Object.keys(next);
    const result: Record<string, unknown> = {};
    let sameCount = 0;

    for (const key of nextKeys) {
      const hasPrev = Object.prototype.hasOwnProperty.call(prev, key);
      const prevVal = hasPrev ? prev[key] : undefined;
      const sharedVal = replaceEqualDeep(prevVal, next[key]);
      result[key] = sharedVal;
      if (hasPrev && Object.is(sharedVal, prevVal)) {
        sameCount += 1;
      }
    }

    if (prevKeys.length === nextKeys.length && sameCount === nextKeys.length) {
      return prev as unknown as T;
    }
    return result as unknown as T;
  }

  return next;
}
