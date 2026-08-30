"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, BrainCircuit, CheckCircle2, ChevronRight, CircleGauge, Database,
  FileHeart, HeartPulse, History, LayoutDashboard, LogOut, Network, Play, Server, Settings,
  SlidersHorizontal, UploadCloud, Waves,
} from "lucide-react";
import {
  Area, AreaChart, CartesianGrid, Line, LineChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from "recharts";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import { Slider } from "@/components/ui/slider";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { authHeaders, clearClientSession, loginHref, type SessionUser } from "@/lib/auth-client";

type NumericValue = number | "";

type Physiology = {
  heartRate: NumericValue; height: NumericValue; weight: NumericValue;
  leftArmSbp: NumericValue; leftArmDbp: NumericValue; rightArmSbp: NumericValue; rightArmDbp: NumericValue;
  leftAnkleSbp: NumericValue; leftAnkleDbp: NumericValue; rightAnkleSbp: NumericValue; rightAnkleDbp: NumericValue;
};

type Simulation = {
  cbsp: number; cardiacOutput: number; map: number; pulsePressure: number;
  boundaryResidualMmhg: number; waveform: Array<{ phase: number; pressure: number; flow: number }>;
};

type TwinTask = {
  id: string;
  case_id: string;
  status: "QUEUED" | "RUNNING" | "SUCCESS" | "FAILED" | "CANCELLED";
  progress: number;
  created_at: string;
  error?: string | null;
  definition: { pipeline_type?: string };
  result?: {
    mask_quality?: { voxel_count?: number };
    centerline_quality?: {
      tree_nodes?: number; tree_branches?: number; skeleton_voxels?: number; cycles_removed?: number;
    };
    simulation_summary?: {
      estimated_cbsp_mmhg?: number; central_dbp_mmhg?: number; central_map_mmhg?: number;
      cardiac_output_l_min?: number; mean_terminal_map_error_mmhg?: number;
      branch_count?: number; terminal_count?: number;
    };
    warnings?: string[];
    artifacts?: Record<string, string>;
  };
};

type GpuDevice = {
  index: number; name: string; utilization_percent: number;
  memory_used_mb: number; memory_total_mb: number; temperature_c: number;
};

type InputMode = "existing_mask" | "segment_cta";
type UploadSlot = "mask" | "dicom" | "seg" | "ooki" | "patientCsv" | "ecg";

const emptyPhysiology: Physiology = {
  heartRate: "", height: "", weight: "",
  leftArmSbp: "", leftArmDbp: "", rightArmSbp: "", rightArmDbp: "",
  leftAnkleSbp: "", leftAnkleDbp: "", rightAnkleSbp: "", rightAnkleDbp: "",
};

function NumericField({ label, value, unit, onChange, disabled = false }: { label: string; value: NumericValue; unit: string; onChange: (value: NumericValue) => void; disabled?: boolean }) {
  return (
    <label className="numeric-field">
      <span>{label}</span>
      <div>
        <Input
          disabled={disabled}
          type="number"
          value={value}
          placeholder={disabled ? "登录" : "--"}
          onChange={(event) => onChange(event.target.value === "" ? "" : Number(event.target.value))}
        />
        <small>{unit}</small>
      </div>
    </label>
  );
}

function Metric({ label, value, unit, detail, tone }: { label: string; value: string; unit: string; detail: string; tone: string }) {
  return (
    <article className={`metric-card ${tone}`}>
      <p>{label}</p><div><strong>{value}</strong>{value !== "--" && <span>{unit}</span>}</div><small>{detail}</small>
    </article>
  );
}

function FilePicker({ label, accept, file, onChange, disabled = false }: { label: string; accept: string; file?: File; onChange: (file?: File) => void; disabled?: boolean }) {
  return (
    <label className={`file-picker ${disabled ? "disabled" : ""}`}>
      <span>{label}</span>
      <input disabled={disabled} type="file" accept={accept} onChange={(event) => onChange(event.target.files?.[0])} />
      <small>{disabled ? "登录后选择文件" : file ? file.name : "点击选择文件"}</small>
    </label>
  );
}

function formatBeijingTime(value: string): string {
  // SQLite drops timezone metadata even though the backend creates UTC values.
  // Treat a timezone-less API timestamp as UTC, then display UTC+8 explicitly.
  const normalized = /(?:Z|[+-]\d{2}:\d{2})$/.test(value) ? value : `${value}Z`;
  const date = new Date(normalized);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat("zh-CN", {
    timeZone: "Asia/Shanghai",
    year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false,
  }).format(date).replaceAll("/", "-");
}

type PipelineState = "pending" | "active" | "complete" | "failed";

function PipelineStep({ state, title, detail }: { state: PipelineState; title: string; detail: string }) {
  return (
    <div className={state}>
      {state === "complete" ? <CheckCircle2 /> : <CircleGauge />}
      <span><strong>{title}</strong><small>{detail}</small></span>
    </div>
  );
}

export default function Home() {
  const [physiology, setPhysiology] = useState<Physiology>(emptyPhysiology);
  const [simulation, setSimulation] = useState<Simulation | null>(null);
  const [loadedResultTaskId, setLoadedResultTaskId] = useState<string | null>(null);
  const [message, setMessage] = useState("等待患者特异性建模任务");
  const [inputMode, setInputMode] = useState<InputMode>("existing_mask");
  const [caseId, setCaseId] = useState("");
  const [files, setFiles] = useState<Partial<Record<UploadSlot, File>>>({});
  const [submitMessage, setSubmitMessage] = useState("尚未提交 · 文件只在选择后上传");
  const [submitting, setSubmitting] = useState(false);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [twinTask, setTwinTask] = useState<TwinTask | null>(null);
  const [taskHistory, setTaskHistory] = useState<TwinTask[]>([]);
  const [selectedPhase, setSelectedPhase] = useState(36);
  const [highlightSource, setHighlightSource] = useState(false);
  const [sessionUser, setSessionUser] = useState<SessionUser | null>(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [gpus, setGpus] = useState<GpuDevice[]>([]);
  const [gpuAvailable, setGpuAvailable] = useState(false);
  const [analysisExpanded, setAnalysisExpanded] = useState(false);
  const quickImportRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/v1/auth/me", { credentials: "include", headers: authHeaders() })
      .then(async (response) => {
        if (cancelled) return;
        if (response.ok) {
          const user = await response.json() as SessionUser;
          setSessionUser(user);
        } else {
          clearClientSession();
          setSessionUser(null);
          window.location.replace(loginHref(window.location.pathname + window.location.hash));
        }
      })
      .catch(() => {
        if (!cancelled) {
          setSessionUser(null);
          window.location.replace(loginHref(window.location.pathname + window.location.hash));
        }
      })
      .finally(() => { if (!cancelled) setAuthChecked(true); });
    return () => { cancelled = true; };
  }, []);

  // Restore the newest patient-specific task after login/page refresh. This
  // also makes tasks completed before a frontend update visible immediately.
  useEffect(() => {
    if (!sessionUser || taskId) return;
    let cancelled = false;
    fetch("/api/v1/tasks?limit=20", { credentials: "include", headers: authHeaders() })
      .then(async (response) => response.ok ? await response.json() as TwinTask[] : [])
      .then((tasks) => {
        if (cancelled) return;
        const patientTasks = tasks.filter((task) => task.definition?.pipeline_type === "patient_specific_1d");
        setTaskHistory(patientTasks);
        const latest = patientTasks[0];
        if (latest) {
          setTaskId(latest.id);
          setCaseId((current) => current || latest.case_id);
        }
      })
      .catch(() => undefined);
    return () => { cancelled = true; };
  }, [sessionUser, taskId]);

  useEffect(() => {
    if (!sessionUser) return;
    let cancelled = false;
    let timer: number | undefined;
    async function refreshGpu() {
      try {
        const response = await fetch("/api/v1/system/gpus", { credentials: "include", headers: authHeaders() });
        const payload = response.ok ? await response.json() : { available: false, devices: [] };
        if (!cancelled) {
          setGpuAvailable(Boolean(payload.available));
          setGpus(payload.devices || []);
        }
      } catch {
        if (!cancelled) setGpuAvailable(false);
      }
      if (!cancelled) timer = window.setTimeout(refreshGpu, 5000);
    }
    refreshGpu();
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [sessionUser]);

  // Poll the real background task and load its saved 1D waveform when it
  // succeeds. Previously the UI only remembered the ID and never read results.
  useEffect(() => {
    if (!sessionUser || !taskId) return;
    let cancelled = false;
    let timer: number | undefined;

    async function pollTask() {
      try {
        const response = await fetch(`/api/v1/tasks/${taskId}`, { credentials: "include", headers: authHeaders() });
        if (!response.ok) throw new Error("无法读取后台任务状态");
        const task = await response.json() as TwinTask;
        if (cancelled) return;
        setTwinTask(task);
        setTaskHistory((current) => [task, ...current.filter((item) => item.id !== task.id)]);

        if (task.status === "SUCCESS") {
          setSubmitMessage(`任务 ${task.id.slice(0, 8)} 已完成 · 结果已加载到工作台`);
          const requestOptions = { credentials: "include" as const, headers: authHeaders() };
          const [artifactResponse, physiologyResponse] = await Promise.all([
            fetch(`/api/v1/tasks/${task.id}/artifact?artifact_path=${encodeURIComponent("simulation_1d.json")}`, requestOptions),
            fetch(`/api/v1/tasks/${task.id}/artifact?artifact_path=${encodeURIComponent("physiology.json")}`, requestOptions),
          ]);
          if (artifactResponse.ok) {
            const result = await artifactResponse.json();
            const summary = result.summary;
            const centralMap = Number(summary.central_map_mmhg);
            const meanMapError = Number(summary.mean_terminal_map_error_mmhg);
            setSimulation({
              cbsp: Number(summary.estimated_cbsp_mmhg),
              cardiacOutput: Number(summary.cardiac_output_l_min),
              map: centralMap,
              pulsePressure: Number(summary.estimated_cbsp_mmhg) - Number(summary.central_dbp_mmhg),
              boundaryResidualMmhg: meanMapError,
              waveform: result.waveform.map((point: { phase: number; pressure_mmhg: number; flow_l_min: number }) => ({
                phase: Math.round(point.phase * 100), pressure: point.pressure_mmhg, flow: point.flow_l_min,
              })),
            });
            setLoadedResultTaskId(task.id);
            setMessage("患者特异性1D任务已完成 · 已加载保存的压力与流量波形");
          }
          if (physiologyResponse.ok) {
            const report = await physiologyResponse.json();
            const value = report.physiology || {};
            setPhysiology({
              heartRate: Number(value.heart_rate), height: Number(value.height_cm), weight: Number(value.weight_kg),
              leftArmSbp: Number(value.left_arm_sbp), leftArmDbp: Number(value.left_arm_dbp),
              rightArmSbp: Number(value.right_arm_sbp), rightArmDbp: Number(value.right_arm_dbp),
              leftAnkleSbp: Number(value.left_ankle_sbp), leftAnkleDbp: Number(value.left_ankle_dbp),
              rightAnkleSbp: Number(value.right_ankle_sbp), rightAnkleDbp: Number(value.right_ankle_dbp),
            });
          }
          return;
        }
        if (task.status === "FAILED" || task.status === "CANCELLED") {
          setSubmitMessage(task.error || `任务已${task.status === "FAILED" ? "失败" : "取消"}`);
          return;
        }
        setSubmitMessage(`任务 ${task.id.slice(0, 8)} ${task.status === "QUEUED" ? "排队中" : "运行中"} · ${task.progress}%`);
        timer = window.setTimeout(pollTask, 2000);
      } catch (error) {
        if (!cancelled) {
          setSubmitMessage(error instanceof Error ? error.message : "读取任务状态失败");
          timer = window.setTimeout(pollTask, 5000);
        }
      }
    }

    pollTask();
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [sessionUser, taskId]);

  const displayedSimulation = twinTask?.status === "SUCCESS" && loadedResultTaskId === taskId ? simulation : null;
  const phasePoint = useMemo(() => {
    if (!displayedSimulation) return null;
    return displayedSimulation.waveform[Math.round(selectedPhase / 100 * Math.max(0, displayedSimulation.waveform.length - 1))] ?? null;
  }, [selectedPhase, displayedSimulation]);

  function update<K extends keyof Physiology>(key: K, value: Physiology[K]) {
    setPhysiology((current) => ({ ...current, [key]: value }));
  }

  function chooseFile(slot: UploadSlot, file?: File) {
    setFiles((current) => ({ ...current, [slot]: file }));
  }

  function focusSourcePanel() {
    setHighlightSource(true);
    document.getElementById("source-input")?.scrollIntoView({ behavior: "smooth", block: "center" });
    window.setTimeout(() => setHighlightSource(false), 1200);
  }

  function goToLogin(next = "/#source-input") {
    window.location.assign(loginHref(next));
  }

  function openQuickImport() {
    if (!authChecked) {
      setSubmitMessage("正在检查登录状态，请稍候…");
      return;
    }
    if (!sessionUser) {
      setSubmitMessage("导入病例数据前需要登录，正在前往登录页…");
      goToLogin("/#source-input");
      return;
    }
    focusSourcePanel();
    quickImportRef.current?.click();
  }

  async function authenticatedFetch(input: RequestInfo | URL, init: RequestInit = {}, next = "/#source-input") {
    const response = await fetch(input, {
      ...init,
      credentials: "include",
      headers: authHeaders(init.headers),
    });
    if (response.status === 401) {
      clearClientSession();
      setSessionUser(null);
      window.location.assign(loginHref(next));
      throw new Error("登录状态已失效，正在重新登录…");
    }
    return response;
  }

  function handleQuickImport(file?: File) {
    if (!file) return;
    const lowerName = file.name.toLowerCase();
    if (lowerName.endsWith(".zip")) {
      setInputMode("segment_cta");
      chooseFile("dicom", file);
      setSubmitMessage(`已选择 CTA/DICOM 压缩包：${file.name} · 请继续补齐 seg、OOKI、生理数据表与 ECG`);
    } else {
      setInputMode("existing_mask");
      chooseFile("mask", file);
      setSubmitMessage(`已选择血管 Mask：${file.name} · 请继续补齐生理数据表与 ECG`);
    }
    window.setTimeout(focusSourcePanel, 0);
  }

  async function uploadFile(file: File): Promise<string> {
    const presign = await authenticatedFetch("/api/v1/files/presign", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, content_type: file.type || "application/octet-stream", project_id: "vesseltwin" }),
    });
    if (!presign.ok) throw new Error("创建上传任务失败，请查看 API 日志");
    const payload = await presign.json();
    const uploaded = await authenticatedFetch(payload.upload_url, { method: "PUT", headers: { "Content-Type": file.type || "application/octet-stream" }, body: file });
    if (!uploaded.ok) throw new Error(`上传失败：${file.name}`);
    return payload.object_key;
  }

  async function submitTwinPipeline() {
    if (!sessionUser) { setSubmitMessage("提交建模任务前需要登录"); goToLogin("/#source-input"); return; }
    if (!caseId.trim()) { setSubmitMessage("请先填写病例编号"); return; }
    const required: UploadSlot[] = inputMode === "existing_mask"
      ? ["mask", "patientCsv", "ecg"]
      : ["dicom", "seg", "ooki", "patientCsv", "ecg"];
    const missing = required.filter((slot) => !files[slot]);
    if (missing.length) { setSubmitMessage(`缺少 ${missing.length} 个必需文件，请检查带 * 的输入项`); return; }
    setSimulation(null);
    setLoadedResultTaskId(null);
    setPhysiology(emptyPhysiology);
    setAnalysisExpanded(false);
    setMessage("新任务尚未完成1D求解，暂不显示波形");
    setSubmitting(true); setSubmitMessage("正在上传并创建异步任务…");
    try {
      const keys: Partial<Record<UploadSlot, string>> = {};
      for (const slot of required) keys[slot] = await uploadFile(files[slot]!);
      const response = await authenticatedFetch("/api/v1/twin/jobs", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          case_id: caseId, input_mode: inputMode,
          mask_object_key: keys.mask,
          dicom_archive_key: keys.dicom, seg_archive_key: keys.seg, ooki_archive_key: keys.ooki,
          patient_csv_key: keys.patientCsv, ecg_object_key: keys.ecg,
          minimum_branch_length_mm: 4,
        }),
      });
      if (!response.ok) throw new Error("任务创建失败，请检查登录状态与服务日志");
      const task = await response.json();
      setTaskId(task.id);
      setTwinTask(task);
      setSubmitMessage(`任务已进入本地后台队列 · ID ${task.id.slice(0, 8)} · 可在任务中心查看`);
    } catch (error) {
      setSubmitMessage(error instanceof Error ? error.message : "提交失败");
    } finally { setSubmitting(false); }
  }

  async function logout() {
    await fetch("/api/v1/auth/logout", { method: "POST", credentials: "include", headers: authHeaders() }).catch(() => undefined);
    clearClientSession();
    window.location.replace("/login");
  }

  function openHistoryTask(task: TwinTask) {
    setSimulation(null);
    setLoadedResultTaskId(null);
    setPhysiology(emptyPhysiology);
    setAnalysisExpanded(false);
    setMessage(task.status === "SUCCESS" ? "正在加载该历史任务保存的1D结果…" : "该任务尚无可加载的1D结果");
    setTaskId(task.id);
    setCaseId(task.case_id);
    setTwinTask(task);
    document.getElementById("workspace")?.scrollIntoView({ behavior: "smooth" });
  }

  const taskProgress = twinTask?.progress ?? 0;
  const taskSucceeded = twinTask?.status === "SUCCESS";
  const taskFailed = twinTask?.status === "FAILED";
  const imageState: PipelineState = taskSucceeded || taskProgress >= 78 ? "complete" : taskFailed ? "failed" : taskId ? "active" : "pending";
  const solverState: PipelineState = taskSucceeded || taskProgress >= 92 ? "complete" : taskFailed && taskProgress >= 78 ? "failed" : taskProgress >= 78 ? "active" : "pending";
  const outletState: PipelineState = taskSucceeded ? "complete" : taskFailed && taskProgress >= 78 ? "failed" : taskProgress >= 78 ? "active" : "pending";
  const gpu0 = gpus.find((gpu) => gpu.index === 0);
  const gpu1 = gpus.find((gpu) => gpu.index === 1);
  const boundaryConsistency = displayedSimulation ? (displayedSimulation.boundaryResidualMmhg < 0.01 ? "数值自洽" : displayedSimulation.boundaryResidualMmhg <= 5 ? "残差较小" : "残差偏高") : "--";

  if (!authChecked || !sessionUser) {
    return <main className="auth-gate"><Waves /><strong>正在进入 VesselTwin AI</strong><span>请先登录或注册账户</span></main>;
  }

  return (
    <main className="app-shell">
      <aside className="sidebar-frame">
        <div className="brand-lockup">
          <div className="brand-mark"><Waves /></div>
          <div><p className="brand-name">VesselTwin <i>AI</i></p><p className="brand-caption">Vascular digital twin</p></div>
        </div>
        <nav className="side-nav" aria-label="主导航">
          <a className="nav-item active" href="#workspace"><LayoutDashboard />建模工作台</a>
          <a className="nav-item" href="#patient"><FileHeart />病例与生理数据</a>
          <a className="nav-item" href="#network"><Network />血管网络</a>
          <a className="nav-item" href="#simulation"><Activity />血流仿真</a>
          <a className="nav-item" href="#copilot"><BrainCircuit />AI 解释</a>
          <a className="nav-item" href="#reports"><Database />实验与报告</a>
          <a className="nav-item" href="#history"><History />历史任务</a>
        </nav>
        <div className="sidebar-spacer" />
        <section className="compute-card">
          <div className="compute-title"><Server />4090 计算节点<span className={`online-dot ${gpuAvailable ? "" : "idle"}`} /></div>
          <div className="gpu-line"><span>GPU 0 · {gpu0?.name || "影像任务"}</span><b>{gpu0 ? `${gpu0.utilization_percent.toFixed(0)}%` : "--"}</b></div><Progress value={gpu0?.utilization_percent ?? 0} />
          <div className="gpu-line second"><span>GPU 1 · {gpu1?.name || "备用计算"}</span><b>{gpu1 ? `${gpu1.utilization_percent.toFixed(0)}%` : "--"}</b></div><Progress value={gpu1?.utilization_percent ?? 0} />
          <p>{gpuAvailable ? `显存 ${gpus.map((gpu) => `GPU${gpu.index} ${gpu.memory_used_mb.toFixed(0)}/${gpu.memory_total_mb.toFixed(0)}MB · ${gpu.temperature_c.toFixed(0)}℃`).join(" ｜ ")}` : "未能读取 nvidia-smi 实时状态"}</p>
        </section>
        <a className="nav-item" href="#settings"><Settings />系统设置</a>
      </aside>

      <section className="content-frame" id="workspace">
        <header className="topbar">
          <div><p className="eyebrow">PATIENT-SPECIFIC HEMODYNAMICS</p><h1>患者特异性血管数字孪生</h1></div>
          <div className="top-actions">
            <Badge variant="outline" className="case-badge"><span className={twinTask?.status === "SUCCESS" ? "status-active" : taskId ? "status-active" : "status-idle"} />{caseId ? `Case ${caseId} · ${twinTask?.status === "SUCCESS" ? "已完成" : twinTask?.status === "FAILED" ? "失败" : taskId ? "建模中" : "待建模"}` : "未选择病例"}</Badge>
            <Button type="button" variant="outline" className="upload-button" onClick={openQuickImport} disabled={!authChecked}><UploadCloud />{authChecked ? "导入 CTA / Mask" : "检查登录状态…"}</Button>
            <input
              ref={quickImportRef}
              className="quick-import-input"
              type="file"
              accept=".nii,.nii.gz,.zip"
              aria-label="快速导入 CTA 或 Mask"
              onChange={(event) => {
                handleQuickImport(event.target.files?.[0]);
                event.currentTarget.value = "";
              }}
            />
            <span className="account-name">{sessionUser.username}</span>
            <Button type="button" variant="outline" className="logout-button" onClick={logout}><LogOut />退出</Button>
          </div>
        </header>

        <div className="workspace-grid">
          <section className="main-column">
            <div className="metric-grid">
              <Metric label="中心收缩压 CBSP" value={displayedSimulation ? String(displayedSimulation.cbsp) : "--"} unit="mmHg" detail={displayedSimulation ? "当前任务1D结果" : "等待当前任务完成"} tone="cyan" />
              <Metric label="心输出量 CO" value={displayedSimulation ? displayedSimulation.cardiacOutput.toFixed(2) : "--"} unit="L/min" detail={displayedSimulation ? "当前任务入口流量估计" : "等待当前任务完成"} tone="blue" />
              <Metric label="平均动脉压 MAP" value={displayedSimulation ? displayedSimulation.map.toFixed(1) : "--"} unit="mmHg" detail={displayedSimulation ? `脉压 ${displayedSimulation.pulsePressure.toFixed(0)} mmHg` : "等待当前任务完成"} tone="violet" />
              <Metric label="边界一致性残差" value={displayedSimulation ? (displayedSimulation.boundaryResidualMmhg < 0.01 ? "<0.01" : displayedSimulation.boundaryResidualMmhg.toFixed(2)) : "--"} unit="mmHg" detail={displayedSimulation ? "数值边界自检，非准确率" : "等待当前任务完成"} tone="green" />
            </div>

            <section className="panel simulation-panel" id="simulation">
              <div className="panel-header">
                <div><p className="panel-kicker">HEMODYNAMIC SIMULATION</p><h2>主动脉压力与流量波形</h2><p>{displayedSimulation ? "滑动心动周期相位，查看当前任务保存的模拟状态。" : `当前任务 ${twinTask?.status || "尚未提交"} · ${taskProgress}%，达到SUCCESS后才显示波形。`}</p></div>
                {phasePoint && <div className="phase-readout"><span>{selectedPhase}% RR</span><strong>{phasePoint.pressure} mmHg</strong><small>{phasePoint.flow} L/min</small></div>}
              </div>
              {displayedSimulation ? (
                <>
                  <div className="chart-wrap">
                    <ResponsiveContainer width="100%" height={254}>
                      <AreaChart data={displayedSimulation.waveform} margin={{ top: 12, right: 10, left: -18, bottom: 0 }}>
                        <defs><linearGradient id="pressureFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#ef5b68" stopOpacity={0.26} /><stop offset="100%" stopColor="#ef5b68" stopOpacity={0} /></linearGradient></defs>
                        <CartesianGrid stroke="rgba(148,163,184,.08)" vertical={false} />
                        <XAxis dataKey="phase" tick={{ fill: "#64748b", fontSize: 10 }} axisLine={false} tickLine={false} unit="%" />
                        <YAxis tick={{ fill: "#64748b", fontSize: 10 }} axisLine={false} tickLine={false} />
                        <Tooltip contentStyle={{ background: "#101923", border: "1px solid rgba(148,163,184,.16)", borderRadius: 10, fontSize: 11 }} />
                        <Area type="monotone" dataKey="pressure" stroke="#f06b75" strokeWidth={2.2} fill="url(#pressureFill)" name="压力 mmHg" />
                      </AreaChart>
                    </ResponsiveContainer>
                    <ResponsiveContainer width="100%" height={88}>
                      <LineChart data={displayedSimulation.waveform} margin={{ top: 4, right: 10, left: -18, bottom: 0 }}>
                        <CartesianGrid stroke="rgba(148,163,184,.06)" vertical={false} />
                        <XAxis dataKey="phase" hide /><YAxis tick={{ fill: "#64748b", fontSize: 9 }} axisLine={false} tickLine={false} />
                        <Line type="monotone" dataKey="flow" stroke="#35c9d3" strokeWidth={1.8} dot={false} name="流量 L/min" />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="phase-slider"><span>0% RR</span><Slider min={0} max={100} step={2} value={[selectedPhase]} onValueChange={(value) => setSelectedPhase(value[0])} /><span>100% RR</span></div>
                </>
              ) : (
                <div className="empty-result large"><Activity /><strong>暂无血流仿真结果</strong><span>导入病例数据并运行仿真后，这里才会显示压力与流量波形。</span></div>
              )}
            </section>

            <section className="panel network-panel" id="network">
              <div className="panel-header"><div><p className="panel-kicker">1D ARTERIAL NETWORK</p><h2>血管段参数与边界映射</h2></div>{taskId && <Badge variant="outline" className="model-badge">任务 {taskId.slice(0, 8)}</Badge>}</div>
              {twinTask?.status === "SUCCESS" && twinTask.result ? (
                <div className="task-result">
                  <div className="result-stat-grid">
                    <div><span>中心线分支</span><strong>{twinTask.result.simulation_summary?.branch_count ?? twinTask.result.centerline_quality?.tree_branches ?? "--"}</strong></div>
                    <div><span>末端出口</span><strong>{twinTask.result.simulation_summary?.terminal_count ?? "--"}</strong></div>
                    <div><span>拓扑节点</span><strong>{twinTask.result.centerline_quality?.tree_nodes ?? "--"}</strong></div>
                    <div><span>Mask 体素</span><strong>{twinTask.result.mask_quality?.voxel_count?.toLocaleString() ?? "--"}</strong></div>
                  </div>
                  <div className="result-note"><CheckCircle2 /><span><strong>患者特异性任务已完成</strong><small>中心线、1D网络、Windkessel边界和压力/流量波形均已保存。</small></span></div>
                  <div className="artifact-list">
                    {Object.keys(twinTask.result.artifacts || {})
                      .filter((path) => ["manifest.json", "simulation_1d.json", "physiology.json", "centerline/centerline_network.json", "centerline/centerline_branches.csv", "centerline/centerline.vtk", "initial_mask.nii.gz"].includes(path))
                      .map((path) => (
                        <a key={path} href={`/api/v1/tasks/${twinTask.id}/artifact?artifact_path=${encodeURIComponent(path)}`} download>
                          <Database />{path}
                        </a>
                      ))}
                  </div>
                  {twinTask.result.warnings?.length ? <p className="result-warning">科研提示：{twinTask.result.warnings[0]}</p> : null}
                </div>
              ) : twinTask?.status === "FAILED" ? (
                <div className="empty-result"><Network /><strong>建模任务失败</strong><span>{twinTask.error || "请查看任务日志"}</span></div>
              ) : (
                <div className="empty-result"><Network /><strong>{taskId ? `正在生成血管网络 · ${twinTask?.progress ?? 0}%` : "暂无血管网络"}</strong><span>{taskId ? "页面会自动读取后台进度，完成后加载中心线、拓扑、仿真波形和结果文件。" : "提交 CTA / Mask 建模任务后显示真实网络参数。"}</span>{taskId ? <Progress value={twinTask?.progress ?? 0} className="task-progress" /> : null}</div>
              )}
            </section>

            <section className="panel history-panel" id="history">
              <div className="panel-header"><div><p className="panel-kicker">TASK HISTORY</p><h2>患者特异性建模历史</h2><p>点击既往任务即可重新加载保存的结果，不会重新计算。</p></div><History /></div>
              {taskHistory.length ? (
                <div className="history-list">
                  {taskHistory.map((task) => (
                    <button key={task.id} type="button" className={task.id === taskId ? "selected" : ""} onClick={() => openHistoryTask(task)}>
                      <span><strong>Case {task.case_id}</strong><small>{formatBeijingTime(task.created_at)}（北京时间）</small></span>
                      <span className={`history-status ${task.status.toLowerCase()}`}>{task.status} · {task.progress}%</span>
                      <code>{task.id.slice(0, 8)}</code>
                    </button>
                  ))}
                </div>
              ) : <div className="empty-result compact"><History /><strong>暂无历史任务</strong><span>完成或提交建模任务后会自动保存在这里。</span></div>}
            </section>
          </section>

          <aside className="right-column">
            <section className={`panel source-card ${highlightSource ? "source-highlight" : ""}`} id="source-input">
              <div className="panel-header compact"><div><p className="panel-kicker">MODEL INPUT</p><h2>选择初始 Mask 来源</h2></div><UploadCloud /></div>
              {authChecked && !sessionUser ? (
                <div className="auth-required-note">
                  <strong>登录后导入病例</strong>
                  <span>登录一次即可继续上传、建模和仿真；成功后会自动返回本工作台。</span>
                  <Button type="button" variant="outline" onClick={() => goToLogin("/#source-input")}>前往登录</Button>
                </div>
              ) : null}
              <label className="case-field"><span>病例编号</span><Input disabled={!sessionUser} placeholder={sessionUser ? "例如 1002" : "请先登录"} value={caseId} onChange={(event) => setCaseId(event.target.value.replace(/[^A-Za-z0-9_-]/g, ""))} /></label>
              <Tabs value={inputMode} onValueChange={(value) => setInputMode(value as InputMode)} className="source-tabs">
                <TabsList><TabsTrigger value="existing_mask">已有 Mask</TabsTrigger><TabsTrigger value="segment_cta">运行初始分割</TabsTrigger></TabsList>
                <TabsContent value="existing_mask">
                  <FilePicker label="二值血管 Mask *" accept=".nii,.nii.gz" file={files.mask} onChange={(file) => chooseFile("mask", file)} disabled={!sessionUser} />
                  <p className="input-hint">支持 3D NIfTI；非零标签会统一转换为二值 Mask。</p>
                </TabsContent>
                <TabsContent value="segment_cta">
                  <FilePicker label="DICOM 压缩包 *" accept=".zip" file={files.dicom} onChange={(file) => chooseFile("dicom", file)} disabled={!sessionUser} />
                  <FilePicker label="TotalSegmentator seg.zip *" accept=".zip" file={files.seg} onChange={(file) => chooseFile("seg", file)} disabled={!sessionUser} />
                  <FilePicker label="OOKI 16-mask.zip *" accept=".zip" file={files.ooki} onChange={(file) => chooseFile("ooki", file)} disabled={!sessionUser} />
                  <p className="input-hint warning">原始 CTA 不能单独运行：必须同时提供两份 seg 掩膜和 16 个 OOKI 掩膜。</p>
                </TabsContent>
              </Tabs>
              <div className="common-files">
                <FilePicker label="四肢血压与身高体重 *" accept=".csv,.xls,.xlsx" file={files.patientCsv} onChange={(file) => chooseFile("patientCsv", file)} disabled={!sessionUser} />
                <p className="input-hint">支持 CSV / XLS / XLSX；后端按文件真实内容自动识别格式。</p>
                <FilePicker label="ECG CSV / DICOM Waveform *" accept=".csv,.dcm,.dicom" file={files.ecg} onChange={(file) => chooseFile("ecg", file)} disabled={!sessionUser} />
              </div>
              <Button onClick={submitTwinPipeline} disabled={submitting || !authChecked} className="run-button"><Play />{submitting ? "正在上传…" : sessionUser ? "提交完整建模任务" : "登录后提交建模任务"}</Button>
              <p className="submit-message">{authChecked && !sessionUser ? "尚未登录 · 登录后才会上传文件和创建任务" : submitMessage}</p>
            </section>

            <section className="panel input-card" id="patient">
              <div className="panel-header compact"><div><p className="panel-kicker">TASK PHYSIOLOGY</p><h2>本次任务生理数据</h2></div><SlidersHorizontal /></div>
              <p className="input-hint physiology-source">由上传的四肢血压/身高体重表和 ECG 自动读取；此处仅展示完整1D任务实际使用的数据。</p>
              <div className="basic-inputs">
                <NumericField label="心率" value={physiology.heartRate} unit="bpm" onChange={(value) => update("heartRate", value)} disabled />
                <NumericField label="身高" value={physiology.height} unit="cm" onChange={(value) => update("height", value)} disabled />
                <NumericField label="体重" value={physiology.weight} unit="kg" onChange={(value) => update("weight", value)} disabled />
              </div>
              <Tabs defaultValue="arm" className="pressure-tabs">
                <TabsList><TabsTrigger value="arm">上肢血压</TabsTrigger><TabsTrigger value="ankle">下肢血压</TabsTrigger></TabsList>
                <TabsContent value="arm"><div className="pressure-grid"><NumericField label="左臂 SBP" value={physiology.leftArmSbp} unit="mmHg" onChange={(value) => update("leftArmSbp", value)} disabled /><NumericField label="左臂 DBP" value={physiology.leftArmDbp} unit="mmHg" onChange={(value) => update("leftArmDbp", value)} disabled /><NumericField label="右臂 SBP" value={physiology.rightArmSbp} unit="mmHg" onChange={(value) => update("rightArmSbp", value)} disabled /><NumericField label="右臂 DBP" value={physiology.rightArmDbp} unit="mmHg" onChange={(value) => update("rightArmDbp", value)} disabled /></div></TabsContent>
                <TabsContent value="ankle"><div className="pressure-grid"><NumericField label="左踝 SBP" value={physiology.leftAnkleSbp} unit="mmHg" onChange={(value) => update("leftAnkleSbp", value)} disabled /><NumericField label="左踝 DBP" value={physiology.leftAnkleDbp} unit="mmHg" onChange={(value) => update("leftAnkleDbp", value)} disabled /><NumericField label="右踝 SBP" value={physiology.rightAnkleSbp} unit="mmHg" onChange={(value) => update("rightAnkleSbp", value)} disabled /><NumericField label="右踝 DBP" value={physiology.rightAnkleDbp} unit="mmHg" onChange={(value) => update("rightAnkleDbp", value)} disabled /></div></TabsContent>
              </Tabs>
              <p className="run-message">{displayedSimulation ? <CheckCircle2 /> : <CircleGauge />}{message}</p>
            </section>

            <section className="panel model-card">
              <div className="model-core"><div className="pulse-ring"><HeartPulse /></div><span>1D</span></div>
              <div className="model-copy"><p className="panel-kicker">MODEL PIPELINE</p><h2>{twinTask?.status === "SUCCESS" ? "患者特异性建模已完成" : taskId ? `患者特异性建模 ${twinTask?.progress ?? 0}%` : "等待患者特异性建模"}</h2></div>
              <div className="pipeline-list">
                <PipelineStep state={imageState} title="影像结构与中心线" detail={imageState === "complete" ? "Mask、中心线、长度和半径已提取" : imageState === "active" ? `正在处理影像结构 · ${taskProgress}%` : imageState === "failed" ? `处理失败 · 停止于 ${taskProgress}%` : "等待 CTA / Mask 输入"} />
                <PipelineStep state={solverState} title="1D 弹性血管求解" detail={solverState === "complete" ? "频域1D血管网络求解已完成" : solverState === "active" ? `正在求解压力与流量 · ${taskProgress}%` : solverState === "failed" ? `求解失败 · 停止于 ${taskProgress}%` : "等待中心线、长度和半径参数"} />
                <PipelineStep state={outletState} title="Windkessel 末端边界" detail={outletState === "complete" ? "末端阻力、顺应性和边界压力已生成" : outletState === "active" ? `正在拟合末端边界 · ${taskProgress}%` : outletState === "failed" ? `边界处理失败 · 停止于 ${taskProgress}%` : "等待四肢血压与出口分组"} />
              </div>
            </section>

            <section className="panel ai-card" id="copilot">
              <div className="ai-title"><BrainCircuit /><div><p className="panel-kicker">RESULT SUMMARY</p><h2>规则生成的结果摘要</h2></div></div>
              {displayedSimulation ? (
                <>
                  <p>当前任务估计 CBSP 为 <strong>{displayedSimulation.cbsp} mmHg</strong>、CO 为 <strong>{displayedSimulation.cardiacOutput.toFixed(2)} L/min</strong>；末端MAP一致性残差为 <strong>{displayedSimulation.boundaryResidualMmhg < 0.01 ? "<0.01" : displayedSimulation.boundaryResidualMmhg.toFixed(2)} mmHg</strong>，状态为<strong>{boundaryConsistency}</strong>。</p>
                  <div className="evidence-note"><span>依据</span>任务 {taskId?.slice(0, 8)} 的生理输入、{twinTask?.result?.simulation_summary?.branch_count ?? "--"} 条分支和保存的1D结果</div>
                  {analysisExpanded ? (
                    <div className="analysis-detail">
                      <p>中心脉压约为 <strong>{displayedSimulation.pulsePressure.toFixed(1)} mmHg</strong>，中心平均压约为 <strong>{displayedSimulation.map.toFixed(1)} mmHg</strong>。</p>
                      <p>网络包含 <strong>{twinTask?.result?.simulation_summary?.branch_count ?? "--"}</strong> 条求解分支和 <strong>{twinTask?.result?.simulation_summary?.terminal_count ?? "--"}</strong> 个Windkessel出口。</p>
                      <p>边界残差只检查由袖带压构造的Windkessel边界是否数值自洽，不代表预测准确率。该摘要由确定性规则生成，并非语言模型诊断；CO和入口波形仍属于模型估计。</p>
                    </div>
                  ) : null}
                  <Button variant="outline" onClick={() => setAnalysisExpanded((value) => !value)}>{analysisExpanded ? "收起完整依据" : "打开完整依据"} <ChevronRight className={analysisExpanded ? "expanded" : ""} /></Button>
                </>
              ) : (
                <div className="empty-result compact"><BrainCircuit /><strong>当前任务暂无结果摘要</strong><span>只有当前任务SUCCESS并加载其1D结果后才生成，不沿用上一任务数据。</span></div>
              )}
            </section>

            <div className="research-notice"><Activity /><p><strong>科研用途</strong><span>当前结果用于工程验证，不构成临床诊断；正式研究需以真实中心线、材料参数和独立测量进行校准。</span></p></div>
          </aside>
        </div>
      </section>
    </main>
  );
}
