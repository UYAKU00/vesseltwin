"use client";

import { FormEvent, useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft, CheckCircle2, LockKeyhole, UserRound, Waves } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { authHeaders, getStoredAccessToken, safeReturnTarget, saveClientSession, type SessionPayload } from "@/lib/auth-client";

function requestedReturnTarget(): string {
  if (typeof window === "undefined") return "/";
  return safeReturnTarget(new URLSearchParams(window.location.search).get("next"), "/");
}

export default function LoginPage() {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const [tab, setTab] = useState<"login" | "register">("login");

  useEffect(() => {
    if (new URLSearchParams(window.location.search).get("mode") === "register") setTab("register");
  }, []);

  useEffect(() => {
    const token = getStoredAccessToken();
    if (!token) return;
    let cancelled = false;
    fetch("/api/v1/auth/me", { credentials: "include", headers: authHeaders() })
      .then((response) => {
        if (!cancelled && response.ok) window.location.replace(requestedReturnTarget());
      })
      .catch(() => undefined);
    return () => { cancelled = true; };
  }, []);

  async function submit(event: FormEvent, mode: "login" | "register") {
    event.preventDefault(); setBusy(true); setMessage("");
    try {
      const response = await fetch(`/api/v1/auth/${mode}`, {
        method: "POST", credentials: "include", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password }),
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.detail || "操作失败");
      }
      const payload = await response.json() as SessionPayload;
      saveClientSession(payload);
      setMessage(mode === "register" ? "注册成功，正在进入工作台…" : "登录成功，正在进入工作台…");
      window.location.replace(requestedReturnTarget());
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "服务暂不可用");
    } finally { setBusy(false); }
  }

  const form = (mode: "login" | "register") => (
    <form onSubmit={(event) => submit(event, mode)} className="auth-form">
      <label><span>用户名</span><div><UserRound /><Input value={username} onChange={(event) => setUsername(event.target.value)} required minLength={3} maxLength={40} pattern="[A-Za-z0-9_-]+" autoComplete="username" /></div></label>
      <label><span>密码</span><div><LockKeyhole /><Input type="password" value={password} onChange={(event) => setPassword(event.target.value)} required minLength={8} maxLength={128} autoComplete={mode === "login" ? "current-password" : "new-password"} /></div></label>
      <Button disabled={busy}>{busy ? "处理中…" : mode === "login" ? "登录" : "创建账户"}</Button>
    </form>
  );

  return (
    <main className="auth-page">
      <Link href="/" className="auth-back"><ArrowLeft />返回工作台</Link>
      <section className="auth-card">
        <div className="auth-brand"><div><Waves /></div><p>VesselTwin <i>AI</i><span>Vascular digital twin</span></p></div>
        <div className="auth-copy"><p className="panel-kicker">RESEARCH WORKSPACE</p><h1>登录建模平台</h1><p>登录后会自动返回刚才的工作台位置。账户用于隔离病例、仿真记录和实验报告。</p></div>
        <Tabs value={tab} onValueChange={(value) => setTab(value as "login" | "register")}>
          <TabsList><TabsTrigger value="login">用户名登录</TabsTrigger><TabsTrigger value="register">注册账户</TabsTrigger></TabsList>
          <TabsContent value="login">{form("login")}</TabsContent>
          <TabsContent value="register">{form("register")}<p className="auth-hint">用户名支持字母、数字、下划线和短横线；密码至少 8 位。</p></TabsContent>
        </Tabs>
        {message ? <div className="auth-message"><CheckCircle2 />{message}</div> : null}
        <p className="auth-safety">仅上传脱敏科研数据。正式开放注册前建议启用管理员审核与 HTTPS。</p>
      </section>
    </main>
  );
}
