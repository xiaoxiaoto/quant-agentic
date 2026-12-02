import { Link2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { HoldingPeriod } from "../../api/types";
import { ALL_HOLDING_PERIODS, DEFAULT_TRAINING_TARGET, TRAINING_TARGET_OPTIONS } from "./types";
import { parseFiniteNumber } from "./validation";

export function HorizonMultiSelect({
  selected,
  onChange,
  options = ALL_HOLDING_PERIODS,
}: {
  selected: HoldingPeriod[];
  onChange: (next: HoldingPeriod[]) => void;
  options?: HoldingPeriod[];
}) {
  const toggle = (period: HoldingPeriod) => {
    if (selected.includes(period)) {
      if (selected.length === 1) return;
      onChange(selected.filter((item) => item !== period));
    } else {
      onChange([...selected, period]);
    }
  };
  return (
    <div className="mt-1 flex flex-wrap gap-1.5">
      {options.map((period) => {
        const active = selected.includes(period);
        return (
          <button
            key={period}
            type="button"
            aria-pressed={active}
            onClick={() => toggle(period)}
            className={`rounded-md border px-2 py-1 text-xs font-medium transition-colors ${
              active
                ? "border-amber-300/60 bg-amber-400/15 text-amber-200"
                : "border-white/10 bg-white/[0.03] text-slate-400 hover:text-slate-200"
            }`}
          >
            {period}
          </button>
        );
      })}
    </div>
  );
}

export function LinkedBadge({ value, label }: { value: string | null | undefined; label: string }) {
  if (!value) return null;
  return (
    <span
      title={value}
      className="mt-1 inline-flex max-w-full items-center gap-1 truncate rounded border border-cyan-400/30 bg-cyan-500/10 px-1.5 py-0.5 text-[10px] text-cyan-200"
    >
      <Link2 className="size-3 shrink-0" />
      <span className="truncate">
        {label}：{value}
      </span>
    </span>
  );
}

export function NumericInputField({
  label,
  value,
  onChange,
  min,
  max,
  step,
  placeholder,
  className = "block",
}: {
  label: string;
  value: number | undefined;
  onChange: (next: number | undefined) => void;
  min?: number;
  max?: number;
  step?: string | number;
  placeholder?: string;
  className?: string;
}) {
  const [draft, setDraft] = useState(value !== undefined && Number.isFinite(value) ? String(value) : "");
  const lastValueRef = useRef(value);

  useEffect(() => {
    if (!Object.is(value, lastValueRef.current)) {
      lastValueRef.current = value;
      setDraft(value !== undefined && Number.isFinite(value) ? String(value) : "");
    }
  }, [value]);

  return (
    <label className={className}>
      <span className="text-slate-400">{label}</span>
      <input
        type="number"
        min={min}
        max={max}
        step={step}
        placeholder={placeholder}
        value={draft}
        onChange={(e) => {
          const raw = e.target.value;
          setDraft(raw);
          const parsed = parseFiniteNumber(raw);
          lastValueRef.current = parsed;
          onChange(parsed);
        }}
        className="field mt-1 w-full px-2.5 py-1.5"
      />
    </label>
  );
}

function formatCommaList(items: string[] | undefined): string {
  return (items ?? []).join(",");
}

function parseCommaList(raw: string): string[] | undefined {
  const items = raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  return items.length > 0 ? items : undefined;
}

export function CommaListInputField({
  label,
  value,
  onChange,
  placeholder,
  className = "block",
}: {
  label: string;
  value: string[] | undefined;
  onChange: (next: string[] | undefined) => void;
  placeholder?: string;
  className?: string;
}) {
  const [draft, setDraft] = useState(() => formatCommaList(value));
  const lastSyncedRef = useRef(formatCommaList(value));

  useEffect(() => {
    const formatted = formatCommaList(value);
    if (formatted !== lastSyncedRef.current) {
      lastSyncedRef.current = formatted;
      setDraft(formatted);
    }
  }, [value]);

  return (
    <label className={className}>
      <span className="text-slate-400">{label}</span>
      <input
        type="text"
        value={draft}
        placeholder={placeholder}
        onChange={(e) => {
          const raw = e.target.value;
          setDraft(raw);
          const parsed = parseCommaList(raw);
          lastSyncedRef.current = formatCommaList(parsed);
          onChange(parsed);
        }}
        className="field mt-1 w-full px-2.5 py-1.5"
      />
    </label>
  );
}

export function TargetSymbolSelect({
  label,
  value,
  onChange,
  options = TRAINING_TARGET_OPTIONS,
  allowEmpty = false,
  emptyLabel = "默认当前标的",
  className = "block",
}: {
  label: string;
  value: string | undefined;
  onChange: (next: string | undefined) => void;
  options?: ReadonlyArray<{ readonly value: string; readonly label: string }>;
  allowEmpty?: boolean;
  emptyLabel?: string;
  className?: string;
}) {
  const fallbackValue = options[0]?.value ?? DEFAULT_TRAINING_TARGET;
  const currentValue = allowEmpty ? (value ?? "") : value || fallbackValue;
  const hasCurrentOption =
    currentValue === "" || options.some((opt) => opt.value === currentValue);
  return (
    <label className={className}>
      <span className="text-slate-400">{label}</span>
      <select
        value={currentValue}
        onChange={(e) => onChange(e.target.value || undefined)}
        className="field mt-1 w-full px-2.5 py-1.5"
      >
        {allowEmpty && <option value="">{emptyLabel}</option>}
        {!hasCurrentOption && <option value={currentValue}>{currentValue}</option>}
        {options.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
    </label>
  );
}
