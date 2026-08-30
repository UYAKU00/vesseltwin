# VesselTwin AI 普通用户部署文档

本版本不使用 Docker，固定部署根目录为：

```text
/mnt/sda/yuyue/project
```

所有代码、Python/Node 环境、SQLite 数据库、上传文件、任务结果和日志都位于该目录下，不需要 `sudo`。

## 1. 前置条件

服务器需要已经具备：

- Linux（当前方案按 Ubuntu 服务器测试思路编写）
- 可用的 `conda` 命令
- NVIDIA 驱动；如需运行 CTA GPU 分割，`nvidia-smi` 必须正常
- 能从服务器访问 Python/Node 包源

先检查：

```bash
conda --version
nvidia-smi
```

这里**不需要** Docker、Docker Compose、NVIDIA Container Toolkit、PostgreSQL、Redis、MinIO 或管理员权限。

## 2. 放置源码

源码必须放在固定位置：

```bash
mkdir -p /mnt/sda/yuyue/project
cd /mnt/sda/yuyue/project
```

解压后确认至少存在：

```text
/mnt/sda/yuyue/project/package.json
/mnt/sda/yuyue/project/server/
/mnt/sda/yuyue/project/scripts/
```

## 3. 一键创建用户态环境

执行：

```bash
cd /mnt/sda/yuyue/project
bash scripts/setup-local.sh
```

脚本会在数据盘创建：

```text
/mnt/sda/yuyue/project/.conda-env     Python 3.11 + Node.js 22
/mnt/sda/yuyue/project/.npm-cache     npm 缓存
/mnt/sda/yuyue/project/data/          SQLite、上传文件、任务工作区
/mnt/sda/yuyue/project/logs/          服务日志
/mnt/sda/yuyue/project/run/           PID 文件
```

同时安装 `/mnt/sda/yuyue/project/server/requirements-gpu.txt`，其中包含 CuPy、SimpleITK、SciPy、scikit-image 与 pydicom，并执行前端 `npm ci` 和 `npm run build`。

V5 同时安装 `openpyxl` 与 `xlrd`，病例生理数据表支持 CSV、XLS、XLSX；后端按文件真实内容识别 Excel 格式，不依赖临时文件扩展名。

## 4. 配置 `.env`

首次安装会由 `.env.example` 生成 `.env`，并自动生成随机 `JWT_SECRET`。

编辑：

```bash
nano /mnt/sda/yuyue/project/.env
```

必须修改：

```text
ADMIN_PASSWORD=你自己的强密码
```

核心路径保持：

```text
PROJECT_ROOT=/mnt/sda/yuyue/project
DATABASE_URL=sqlite:////mnt/sda/yuyue/project/data/vesseltwin.db
OBJECT_STORE_ROOT=/mnt/sda/yuyue/project/data/storage
JOB_DATA_ROOT=/mnt/sda/yuyue/project/data/jobs
LOG_ROOT=/mnt/sda/yuyue/project/logs
```

如果暂时不部署本地语言模型，下列配置全部留空即可：

```text
LLM_BASE_URL=
LLM_API_KEY=
LLM_CHAT_MODEL=
LLM_EMBEDDING_MODEL=
```

这不会影响病例管理、上传、中心线、1D 求解和 CTA 分割。AI 工作流会自动使用规则回退，知识库使用本地哈希 embedding。

## 5. GPU 自检

激活项目环境：

```bash
conda activate /mnt/sda/yuyue/project/.conda-env
```

检查 CuPy：

```bash
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceCount()); print(cp.cuda.Device(0).compute_capability)"
```

再检查项目的 GPU 后端：

```bash
cd /mnt/sda/yuyue/project/server
python -c "from vendor.cta_frangi.gpu_ops import get_gpu_backend; get_gpu_backend(); print('GPU kernel OK')"
```

只要宿主机 NVIDIA 驱动正常，这一步不需要容器运行时。

## 6. 启动

```bash
cd /mnt/sda/yuyue/project
/mnt/sda/yuyue/project/scripts/start-local.sh
```

它会启动两个普通用户进程：

```text
FastAPI  127.0.0.1:8000
Next.js  0.0.0.0:3000
```

Next.js 会把 `/api/*` 转发给本机 FastAPI，因此浏览器只需要访问：

```text
http://服务器IP:3000/
```

API 健康检查：

```bash
curl http://127.0.0.1:8000/health
```

预期：

```json
{"status":"ok","service":"vesseltwin-api"}
```

## 7. 查看运行状态和日志

```bash
cd /mnt/sda/yuyue/project
/mnt/sda/yuyue/project/scripts/status-local.sh
```

日志：

```bash
tail -f /mnt/sda/yuyue/project/logs/api.log
tail -f /mnt/sda/yuyue/project/logs/web.log
```

停止：

```bash
/mnt/sda/yuyue/project/scripts/stop-local.sh
```

重新启动：

```bash
/mnt/sda/yuyue/project/scripts/start-local.sh
```

## 8. 数据保存位置

SQLite：

```text
/mnt/sda/yuyue/project/data/vesseltwin.db
```

用户上传文件：

```text
/mnt/sda/yuyue/project/data/storage/uploads/<用户名>/...
```

任务结果：

```text
/mnt/sda/yuyue/project/data/storage/results/<用户名>/<病例>/<任务ID>/
```

任务临时工作区：

```text
/mnt/sda/yuyue/project/data/jobs/<任务ID>/
```

因此备份时至少复制 `data/` 和 `.env`。

## 9. 两张 RTX 4090 的使用

当前 CTA 分割默认显式使用 GPU 0，并且后台队列默认：

```text
BACKGROUND_WORKERS=1
```

这是为了避免一个全身 CTA 任务已经占用大量内存时，又并行启动第二个大任务导致 CPU RAM 或显存峰值过高。

如果以后部署本地 vLLM，可单独让它使用 GPU 1，例如：

```bash
CUDA_VISIBLE_DEVICES=1 <你的 vLLM 启动命令>
```

然后把 `.env` 中的 `LLM_BASE_URL` 指向其 OpenAI-compatible API。平台本身并不要求本地 LLM。

## 10. 更新源码

更新后执行：

```bash
cd /mnt/sda/yuyue/project
/mnt/sda/yuyue/project/.conda-env/bin/python -m pip install -r /mnt/sda/yuyue/project/server/requirements-gpu.txt
PATH=/mnt/sda/yuyue/project/.conda-env/bin:$PATH npm ci
PATH=/mnt/sda/yuyue/project/.conda-env/bin:$PATH npm run build
/mnt/sda/yuyue/project/scripts/stop-local.sh
/mnt/sda/yuyue/project/scripts/start-local.sh
```

## 11. 常见问题

### `nvidia-smi` 正常，但 CuPy 报错

先执行：

```bash
/mnt/sda/yuyue/project/.conda-env/bin/python -c "import cupy; print(cupy.show_config())"
```

重点检查 NVIDIA driver 与 CUDA runtime 兼容情况。这里与 Docker 权限无关。

### 3000 端口不能从自己电脑访问

先在服务器本机检查：

```bash
curl http://127.0.0.1:3000/
```

如果本机正常但外部打不开，说明是校内服务器防火墙/网络策略问题。没有管理员权限时，可使用学校已有反向代理、SSH 端口转发或让管理员开放端口。

### SSH 断开后服务会不会停止

不会。`start-local.sh` 使用 `nohup` 后台启动，并把 PID 写入 `/mnt/sda/yuyue/project/run/`。

### 能否直接删除 Docker 相关内容

本版本已移除 Dockerfile、Compose 和容器专用配置；部署只依赖项目目录中的用户态环境。

### Next.js 报 `Cannot find module 'cloudflare:workers'`

这是旧版 Cloudflare/D1 模板文件被 Next.js TypeScript 扫描导致的，不是 npm、VPN 或 CUDA 故障。当前本地部署版已经将 `db/`、`worker/`、`examples/`、Vinext/Vite 构建模板排除在 Next.js 编译范围外，并由 FastAPI + SQLite 负责持久化。覆盖新版源码后重新执行：

```bash
npm --prefix /mnt/sda/yuyue/project run build
```

## 12. V3 工作台真实状态与导入按钮更新

新版首页已移除所有前端 mock 数值。首次登录后看到 `--`、空波形和空网络属于正常状态；只有导入病例并完成真实仿真后才显示结果。

右上角“导入 CTA / Mask”现在是实际文件入口：

- 选择 `.nii` / `.nii.gz`：自动切换到“已有 Mask”；
- 选择 `.zip`：自动切换到“运行初始分割”，并将该压缩包作为 DICOM/CTA 输入；
- 选中文件后右侧 MODEL INPUT 卡片会高亮，并提示继续补齐所需文件。

覆盖此版本后不需要重建 Conda 环境，也不需要重新 `npm ci`。只需重新构建前端并重启：

```bash
rm -rf /mnt/sda/yuyue/project/.next
PATH=/mnt/sda/yuyue/project/.conda-env/bin:$PATH npm --prefix /mnt/sda/yuyue/project run build
/mnt/sda/yuyue/project/scripts/stop-local.sh
/mnt/sda/yuyue/project/scripts/start-local.sh
```

如果通过校外 VPN + SSH 使用服务器，推荐继续使用 SSH 端口转发，在本机浏览器访问 `http://localhost:3000`，无需开放服务器公网/校内 3000 端口。

## V4：登录与 SSH 端口转发修复

- 登录/注册成功后自动返回原工作台位置，不再停留在登录页。
- 工作台启动时主动验证 `/api/v1/auth/me`，登录一次后上传、建模和仿真共享同一会话。
- FastAPI HttpOnly Cookie 保留；前端同时使用当前标签页 `sessionStorage` 中的 Access Token 作为 Bearer 兼容通道，适配 VPN + SSH 转发。
- 未登录时患者文件选择器禁用，避免选择文件后才跳转登录导致文件选择丢失。
- 当前推荐本地转发：`localhost:3001 -> server 127.0.0.1:3000`。

```powershell
ssh -L 3001:127.0.0.1:3000 -L 8000:127.0.0.1:8000 yuyue@10.8.144.200
```

浏览器访问 `http://localhost:3001`。
