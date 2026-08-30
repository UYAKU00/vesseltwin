# 非 Docker 版本改动摘要

本次改动针对固定服务器目录 `/mnt/sda/yuyue/project`，目标是在无管理员权限条件下直接运行 VesselTwin AI。

## 运行架构改动

- PostgreSQL + pgvector → SQLite + JSON embedding
- MinIO → `/mnt/sda/yuyue/project/data/storage` 本地文件系统
- Redis/Celery → Python 进程内后台任务队列
- Docker/Nginx → Next.js `:3000` + FastAPI `127.0.0.1:8000`
- Docker GPU passthrough → 宿主机 NVIDIA driver + CuPy
- `/app` 容器工作目录 → `/mnt/sda/yuyue/project/server`

## 新增脚本

- `scripts/setup-local.sh`
- `scripts/start-local.sh`
- `scripts/stop-local.sh`
- `scripts/status-local.sh`
- `scripts/deploy.sh` 已改为本机用户态部署入口

## 删除内容

- Dockerfile
- docker-compose.yml
- server/Dockerfile / Dockerfile.gpu
- Nginx 容器配置
- PostgreSQL 初始化 SQL

## 文档同步

重点同步更新：

1. `docs/deployment.md`
2. `docs/architecture.md`
3. `docs/resume.md`

同时更新 README、API、安全说明和 CTA 分割代码默认路径。

## 2026-08-26 absolute-path fix

- Deployment root is fixed to `/mnt/sda/yuyue/project`.
- `setup-local.sh` no longer depends on the shell's current working directory.
- Python dependency installation now reads `/mnt/sda/yuyue/project/server/requirements-gpu.txt` by absolute path.
- `requirements-gpu.txt` includes `/mnt/sda/yuyue/project/server/requirements.txt` by absolute path.
- npm install/build/start commands use `npm --prefix /mnt/sda/yuyue/project`.
- Deployment documentation uses absolute executable paths.

## 2026-08-26 — Next.js native build cleanup

- Removed the frontend's compile-time dependency on `cloudflare:workers` / D1.
- Limited `tsconfig.json` to the actual Next.js application source tree.
- Excluded legacy Cloudflare Worker, Vinext, D1 examples and build helper files from Next.js type checking.
- `db/index.ts` is now a Cloudflare-free guard module; the native deployment uses the FastAPI backend's SQLite database at `/mnt/sda/yuyue/project/data/vesseltwin.db`.

## V4 - 登录状态与返回工作台修复

- 登录/注册成功后不再依赖延时器，立即使用 `window.location.replace()` 返回 `next` 指定的工作台位置。
- 登录 API 返回的 access token 同步保存到当前标签页的 `sessionStorage`，后续请求继续优先兼容 HttpOnly Cookie，同时携带 Bearer token，适配 SSH 端口转发/反向代理场景。
- 首页加载时主动调用 `/api/v1/auth/me` 恢复登录状态；401 时才清理本地会话并重新登录。
- 导入、文件上传、完整建模和血流仿真统一走 authenticated fetch，不再各自显示模糊的“请先登录”。
- 未登录时病例文件选择器禁用，避免用户先选择大文件、提交时才发现需要登录并因页面跳转丢失文件选择。
- `ALLOWED_ORIGINS` 示例增加 `localhost:3001` / `127.0.0.1:3001`，匹配当前 SSH 本地端口转发使用方式。

## V5 patient table compatibility

- 生理数据输入由“患者 CSV”升级为“CSV / XLS / XLSX”。
- 通过文件头识别 XLS/XLSX，不依赖后台工作目录中的 `.csv` 临时文件名。
- CSV 增加逗号、分号、Tab、竖线分隔符以及常见中文/Windows 编码兼容。
- 前端文件选择器同步允许 `.csv,.xls,.xlsx`。
# V6：本地启动可靠性与任务隐私修复

- `start-local.sh` 会检测缺失或过期的 Next.js 构建并自动重建。
- Web/API 启动后都进行健康检查；进程秒退时直接在终端显示日志尾部并返回失败。
- Web 直接由项目 Node 运行 Next.js，不再依赖 `npm run start` 包装进程保存 PID。
- `status-local.sh` 同时显示 Web 健康状态和停止进程的最后一行日志。
- 修复登录页 ESLint 错误；未注册用户名与密码错误分别提示。
- 任务 WebSocket 增加登录和任务所有权校验，避免跨用户读取任务日志。
- 上传对象键加入随机目录，防止同名文件覆盖仍在排队任务的输入。
# V7：后台任务结果接入前端

- 登录后自动恢复最近一次患者特异性建模任务，刷新页面不会丢失结果。
- 前端每 2 秒轮询真实任务状态和进度，失败时直接显示后台错误。
- 成功后自动加载 `simulation_1d.json` 并显示 CBSP、CO、MAP、压力波和流量波。
- 展示中心线分支数、末端出口数、拓扑节点数和 Mask 体素数。
- 新增按用户和任务鉴权的结果文件下载接口。
- 工作台可下载中心线 JSON/CSV/VTK、仿真结果、生理参数、Manifest 和标准化 Mask。
# V8：登录门禁、历史任务与模型入口清理

- 未登录访问工作台会先跳转到登录/注册页面，不再暴露空工作台。
- 增加明确的用户名和退出按钮；退出后返回登录页。
- 登录页恢复可控的“登录/注册”标签，支持 `?mode=register` 直接打开注册。
- 新增患者特异性历史任务区，可重新加载既往成功任务和下载保存结果，无需重算。
- 原“个体化生理输入”改为只读的“本次任务生理数据”，自动读取任务保存的 `physiology.json`。
- 工作台移除调用简化 `digital_twin.py` 的手工快速估算按钮，图表仅展示完整中心线网络 1D 求解器的结果。
# V9：北京时间与真实流水线状态

- SQLite 返回的不带时区时间按 UTC 解析，并统一转换为 `Asia/Shanghai` 北京时间显示。
- 历史任务时间增加“北京时间”标识，避免把 UTC 时间误当成本地时间。
- 模型流水线三阶段接入真实任务状态和进度，不再使用固定的等待文案。
- 影像/中心线完成阈值为 78%，1D 求解和 Windkessel 完成阈值为 92%，任务成功后三阶段全部标记完成。
- 当前运行阶段显示实时百分比与旋转动画；失败阶段显示停止进度和红色状态。
# V10：任务结果隔离、实时GPU与边界残差

- 波形与指标绑定到具体任务 ID；非 SUCCESS 任务绝不显示上一任务的 `simulation_1d.json`。
- 提交新任务或切换历史任务时立即清空旧波形、旧生理数据和旧摘要。
- 新增鉴权保护的 `/api/v1/system/gpus`，通过固定 `nvidia-smi` 查询实时利用率、显存和温度。
- GPU 卡每 5 秒刷新，不再显示固定 `--`。
- 原 Copilot 静态模板改为“规则生成的结果摘要”，根据当前任务的压力、CO、分支数、出口数动态生成，并支持展开依据。
- 原“边界拟合误差 0%”改为“边界一致性残差 mmHg”，明确它是数值自检而非准确率或独立验证。
