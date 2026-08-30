import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";

const page = fs.readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");

test("dashboard starts without demo patient or demo simulation values", () => {
  for (const forbidden of ["Case 1002 · 已脱敏", "5.81", "85.4", "4.9", "GPU 0 · 影像任务</span><b>37%", "GPU 1 · 本地模型</span><b>61%"])
    assert.equal(page.includes(forbidden), false, `unexpected demo literal: ${forbidden}`);
  assert.match(page, /useState<Simulation \| null>\(null\)/);
  assert.match(page, /useState\(""\)/);
});

test("top CTA Mask import button has a real file-picker interaction", () => {
  assert.match(page, /onClick=\{openQuickImport\}/);
  assert.match(page, /quickImportRef\.current\?\.click\(\)/);
  assert.match(page, /accept="\.nii,\.nii\.gz,\.zip"/);
  assert.match(page, /handleQuickImport/);
});

test("failed backend simulation never falls back to fabricated demo results", () => {
  assert.equal(page.includes("setSimulation(simulate(physiology))"), false);
  assert.equal(page.includes("在线演示模型已收敛"), false);
  assert.doesNotMatch(page, /\/api\/v1\/simulations/);
  assert.match(page, /simulation_1d\.json/);
});

test("login stores bearer fallback and immediately returns to requested workbench target", () => {
  const login = fs.readFileSync(new URL("../app/login/page.tsx", import.meta.url), "utf8");
  const auth = fs.readFileSync(new URL("../lib/auth-client.ts", import.meta.url), "utf8");
  assert.match(login, /saveClientSession\(payload\)/);
  assert.match(login, /window\.location\.replace\(requestedReturnTarget\(\)\)/);
  assert.match(login, /URLSearchParams\(window\.location\.search\).*get\("next"\)/s);
  assert.match(auth, /sessionStorage\.setItem\(ACCESS_TOKEN_KEY/);
  assert.match(auth, /Authorization.*Bearer/s);
});

test("protected modeling requests reuse the authenticated session and redirect expired sessions to login", () => {
  assert.match(page, /fetch\("\/api\/v1\/auth\/me"/);
  assert.match(page, /authenticatedFetch\("\/api\/v1\/files\/presign"/);
  assert.match(page, /authenticatedFetch\("\/api\/v1\/twin\/jobs"/);
  assert.match(page, /response\.status === 401/);
  assert.match(page, /window\.location\.assign\(loginHref\(next\)\)/);
});

test("unauthenticated users are stopped before choosing protected patient files", () => {
  assert.match(page, /disabled=\{!sessionUser\}/);
  assert.match(page, /登录后导入病例/);
  assert.match(page, /goToLogin\("\/#source-input"\)/);
});


test("patient physiology input accepts CSV XLS and XLSX", () => {
  assert.match(page, /label="四肢血压与身高体重 \*" accept="\.csv,\.xls,\.xlsx"/);
  assert.match(page, /支持 CSV \/ XLS \/ XLSX/);
});

test("task websocket checks authentication and task ownership", () => {
  const api = fs.readFileSync(new URL("../server/medflow/main.py", import.meta.url), "utf8");
  assert.match(api, /websocket\.cookies\.get\("access_token"\)/);
  assert.match(api, /record\.owner != username/);
});

test("completed twin tasks are polled and rendered with downloadable artifacts", () => {
  const api = fs.readFileSync(new URL("../server/medflow/main.py", import.meta.url), "utf8");
  assert.match(page, /\/api\/v1\/tasks\?limit=20/);
  assert.match(page, /\/api\/v1\/tasks\/\$\{taskId\}/);
  assert.match(page, /simulation_1d\.json/);
  assert.match(page, /患者特异性任务已完成/);
  assert.match(page, /artifact-list/);
  assert.match(api, /download_task_artifact/);
  assert.match(api, /record\.owner != user/);
});

test("workspace requires authentication and exposes reusable task history", () => {
  assert.match(page, /window\.location\.replace\(loginHref/);
  assert.match(page, /if \(!authChecked \|\| !sessionUser\)/);
  assert.match(page, /历史任务/);
  assert.match(page, /openHistoryTask/);
  assert.match(page, /taskHistory\.map/);
  assert.match(page, /退出/);
});

test("physiology panel displays full-pipeline inputs instead of demo simulation controls", () => {
  assert.match(page, /本次任务生理数据/);
  assert.match(page, /physiology\.json/);
  assert.doesNotMatch(page, /运行拟合与仿真/);
  assert.doesNotMatch(page, /authenticatedFetch\("\/api\/v1\/simulations"/);
});

test("history timestamps are converted from UTC to Beijing time", () => {
  assert.match(page, /formatBeijingTime/);
  assert.match(page, /timeZone: "Asia\/Shanghai"/);
  assert.match(page, /北京时间/);
});

test("pipeline stages reflect real task progress instead of static labels", () => {
  assert.match(page, /type PipelineState/);
  assert.match(page, /taskProgress >= 78/);
  assert.match(page, /taskProgress >= 92/);
  assert.match(page, /PipelineStep state=\{imageState\}/);
  assert.match(page, /PipelineStep state=\{solverState\}/);
  assert.match(page, /PipelineStep state=\{outletState\}/);
});

test("a running task cannot display a previous task waveform", () => {
  assert.match(page, /loadedResultTaskId === taskId/);
  assert.match(page, /twinTask\?\.status === "SUCCESS"/);
  assert.match(page, /setLoadedResultTaskId\(null\)/);
  assert.match(page, /新任务尚未完成1D求解/);
});

test("GPU card reads live nvidia-smi data through an authenticated endpoint", () => {
  const api = fs.readFileSync(new URL("../server/medflow/main.py", import.meta.url), "utf8");
  assert.match(page, /\/api\/v1\/system\/gpus/);
  assert.match(page, /gpu0\.utilization_percent/);
  assert.match(api, /--query-gpu=index,name,utilization\.gpu/);
});

test("result summary is dynamic and does not pretend to be an LLM response", () => {
  assert.match(page, /规则生成的结果摘要/);
  assert.match(page, /analysisExpanded/);
  assert.match(page, /simulation_summary\?\.branch_count/);
  assert.doesNotMatch(page, /VESSELTWIN COPILOT/);
});

test("boundary metric is labeled as a numerical residual, not accuracy", () => {
  assert.match(page, /边界一致性残差/);
  assert.match(page, /数值边界自检，非准确率/);
  assert.doesNotMatch(page, /边界拟合误差/);
});
