import { memo, useEffect, useRef, useState } from "react";
import type { JDAuthStatusResponse } from "../api/types";
import type { AccountActionResult } from "./portalData";
import { formatBjtMonthDayTime } from "./portalTime";

interface PortalAccountDialogProps {
  open: boolean;
  onClose: () => void;
  jdAuth: JDAuthStatusResponse | null;
  jdAuthFailed?: boolean;
  onVerifyAuth: () => Promise<AccountActionResult>;
  onRenewAuth: () => Promise<AccountActionResult>;
  onStartLogin: () => Promise<AccountActionResult>;
  onCompleteLogin: () => Promise<AccountActionResult>;
  onLogout: () => Promise<AccountActionResult>;
}

function formatRemaining(seconds: number | null | undefined): { text: string; pct: string } {
  if (seconds == null || seconds <= 0) return { text: "0 小时", pct: "0%" };
  const days = Math.floor(seconds / 86400);
  const hours = Math.floor((seconds % 86400) / 3600);
  const pct = Math.max(4, Math.min(100, Math.round((seconds / (7 * 86400)) * 100)));
  return { text: days > 0 ? `${days} 天 ${hours} 小时` : `${hours} 小时`, pct: `${pct}%` };
}

function getSafeHttpsUrl(raw: string | null | undefined): string | null {
  if (!raw) return null;
  try {
    const parsed = new URL(raw);
    return parsed.protocol === "https:" ? parsed.toString() : null;
  } catch {
    return null;
  }
}

export const PortalAccountDialog = memo(function PortalAccountDialog({
  open,
  onClose,
  jdAuth,
  jdAuthFailed = false,
  onVerifyAuth,
  onRenewAuth,
  onStartLogin,
  onCompleteLogin,
  onLogout,
}: PortalAccountDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [pendingUrl, setPendingUrl] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{ ok: boolean; text: string } | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open) {
      if (!dialog.open) {
        if (typeof dialog.showModal === "function") dialog.showModal();
        else dialog.setAttribute("open", "");
      }
    } else if (dialog.open) {
      if (typeof dialog.close === "function") dialog.close();
      else dialog.removeAttribute("open");
    }
  }, [open]);

  // 后端 pending_login 失效或已登录时自动清理临时授权链接
  const activeAuthorizeUrl = jdAuth?.pending_login
    ? (getSafeHttpsUrl(jdAuth.authorize_url) ?? getSafeHttpsUrl(pendingUrl))
    : null;

  const loggedIn = Boolean(jdAuth?.logged_in);
  const pendingLogin = Boolean(jdAuth?.pending_login);
  const remain = formatRemaining(jdAuth?.usable_seconds);
  const expireText = formatBjtMonthDayTime(jdAuth?.expires_at, {
    fallback: loggedIn ? "有效" : "未授权",
  });

  const statusText = jdAuthFailed
    ? "后端未连接"
    : jdAuth === null
      ? "状态读取中"
      : loggedIn
        ? jdAuth.reauth_recommended
          ? "即将到期"
          : "授权有效"
        : pendingLogin
          ? "等待扫码确认"
          : "未授权";

  const run = async (key: string, action: () => Promise<AccountActionResult>) => {
    if (busy !== null) return;
    setBusy(key);
    try {
      const res = await action();
      setFeedback({ ok: res.ok, text: res.message });
      if (key === "login" && res.ok) {
        setPendingUrl(getSafeHttpsUrl(res.authorizeUrl));
      } else if ((key === "complete" || key === "logout") && res.ok) {
        setPendingUrl(null);
      }
    } finally {
      setBusy(null);
    }
  };

  return (
    <dialog
      id="account-dialog"
      className="account-dialog"
      ref={dialogRef}
      aria-labelledby="account-title"
      onClose={onClose}
    >
      <div className="dialog-top">
        <span className="category">账号与授权</span>
        <button className="text-link" type="button" onClick={onClose}>
          关闭
        </button>
      </div>

      <div className="account-head">
        <span className="account-avatar" aria-hidden="true">
          京
        </span>
        <div>
          <h2 id="account-title">京东黄金账号</h2>
          <p>浏览器授权登录 · 本地凭据托管</p>
        </div>
        <span className="account-status" data-state={loggedIn ? "active" : "expired"}>
          {statusText}
        </span>
      </div>

      <dl className="account-grid">
        <div>
          <dt>授权到期</dt>
          <dd>{expireText}</dd>
        </div>
        <div>
          <dt>续期方式</dt>
          <dd>{jdAuth?.refresh_supported ? "支持无感续期" : "浏览器重登"}</dd>
        </div>
        <div>
          <dt>同步范围</dt>
          <dd>持仓 · 账单 · 早报</dd>
        </div>
      </dl>

      <div className="account-meter">
        <div className="account-meter-top">
          <span>剩余可用时长</span>
          <b>{remain.text}</b>
        </div>
        <div className="account-meter-bar">
          <i style={{ ["--fill" as string]: remain.pct }} />
        </div>
      </div>

      <div className="account-actions">
        <button
          type="button"
          className="account-btn gold"
          disabled={busy !== null}
          onClick={() => void run("login", onStartLogin)}
        >
          {busy === "login" ? "正在启动登录…" : loggedIn ? "浏览器重新登录" : "启动浏览器登录"}
        </button>

        {activeAuthorizeUrl && (
          <a
            className="account-btn gold"
            href={activeAuthorizeUrl}
            target="_blank"
            rel="noreferrer"
          >
            打开京东授权页 ↗
          </a>
        )}

        {pendingLogin && (
          <button
            type="button"
            className="account-btn"
            disabled={busy !== null}
            onClick={() => void run("complete", onCompleteLogin)}
          >
            {busy === "complete" ? "回传凭据中…" : "确认已完成登录"}
          </button>
        )}

        {loggedIn && jdAuth?.refresh_supported && (
          <button
            type="button"
            className="account-btn"
            disabled={busy !== null}
            onClick={() => void run("renew", onRenewAuth)}
          >
            {busy === "renew" ? "续期中…" : "续期授权"}
          </button>
        )}

        <button
          type="button"
          className="account-btn"
          disabled={busy !== null}
          onClick={() => void run("verify", onVerifyAuth)}
        >
          {busy === "verify" ? "复核中…" : "复核授权"}
        </button>

        {loggedIn && (
          <button
            type="button"
            className="account-btn danger"
            disabled={busy !== null}
            onClick={() => void run("logout", onLogout)}
          >
            {busy === "logout" ? "注销中…" : "注销授权"}
          </button>
        )}
      </div>

      {feedback && (
        <p
          role="status"
          className="account-note"
          style={{ color: feedback.ok ? "#84f2cb" : "#ffb0a2" }}
        >
          {feedback.text}
        </p>
      )}

      <ol className="account-flow" aria-label="浏览器授权登录流程">
        <li data-done={pendingLogin || loggedIn ? "" : undefined}>
          <b>启动登录</b>点击上方按钮创建本地授权会话
        </li>
        <li data-done={loggedIn ? "" : undefined}>
          <b>扫码确认</b>打开京东授权页并用京东 App 扫码
        </li>
        <li data-done={loggedIn ? "" : undefined}>
          <b>回传凭据</b>点击「确认已完成登录」落盘凭据
        </li>
        <li data-done={loggedIn && !jdAuth?.reauth_recommended ? "" : undefined}>
          <b>到期前续期</b>临期可一键续期或重新登录
        </li>
      </ol>

      <p className="account-note">
        凭据仅保存在本机，不上传任何服务器。账号仅用于读取持仓与账单以完成对账，不会发起真实交易。
      </p>
    </dialog>
  );
});
