import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { QlibExperimentListResponse } from "../api/types";
import { formatBeijingTime } from "../quotes";

export function QlibExperimentsPanel() {
  const [runs, setRuns] = useState<QlibExperimentListResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setError(null);
    void api.listQlibExperiments(10, controller.signal)
      .then((result) => {
        if (!controller.signal.aborted) setRuns(result);
      })
      .catch((cause: unknown) => {
        if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : "读取 Qlib 实验失败。");
      });
    return () => controller.abort();
  }, [attempt]);

  return (
    <section className="surface p-5" aria-label="Qlib 实验记录">
      <h3 className="section-heading">最近的 Qlib 实验</h3>
      {error ? (
        <div className="mt-3 space-y-2 text-xs">
          <p role="alert" className="text-rose-300">{error}</p>
          <button type="button" className="secondary-button" onClick={() => setAttempt((value) => value + 1)}>重新读取</button>
        </div>
      ) : !runs ? (
        <p role="status" className="mt-3 text-xs text-slate-400">正在读取实验记录…</p>
      ) : runs.experiments.length === 0 ? (
        <p className="mt-3 text-xs text-slate-400">暂无 Qlib 实验记录。</p>
      ) : (
        <ul className="mt-3 divide-y divide-white/10 text-xs">
          {runs.experiments.map((run) => (
            <li key={run.run_id} className="space-y-1 py-2.5">
              <strong className="text-slate-100">{run.experiment_name}</strong>
              <p className="break-all text-slate-400">{run.run_id} · {run.model_type} · {run.instruments.join("、")}</p>
              <p className="text-slate-400">{formatBeijingTime(run.created_at)}</p>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
