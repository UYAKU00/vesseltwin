# VesselTwin AI

VesselTwin AI 是面向血管影像科研的患者特异性数字孪生建模平台。它将 CTA/血管 Mask、中心线与四肢血压等数据组织成可追踪的建模任务，支持 1D 弹性血管网络、Windkessel 末端边界、压力/流量波形展示以及有证据的大模型解释。

> 当前仓库是科研原型，不用于临床诊断。完整建模任务已接入 CTA 分割程序、自动中心线和线性化 1D 血管网络求解器；正式科研结论仍需独立数值与实验验证。

## 当前部署方式

本版本专门适配普通用户权限服务器，**不依赖 Docker、PostgreSQL、Redis、Celery、MinIO 或系统级 Nginx**。项目固定部署在：

```text
/mnt/sda/yuyue/project
```

运行时组件：

- 前端：Next.js，端口 `3000`
- 后端：FastAPI/Uvicorn，仅监听 `127.0.0.1:8000`
- 数据库：SQLite，`/mnt/sda/yuyue/project/data/vesseltwin.db`
- 文件：本地对象目录，`/mnt/sda/yuyue/project/data/storage/`
- 任务：Python 进程内后台线程队列，默认单 Worker，避免多个大影像任务同时抢内存/GPU
- GPU：宿主机 NVIDIA 驱动 + Python/CuPy，CTA 分割默认使用 GPU 0
- 大模型：可选 OpenAI-compatible API；未配置时工作流和 RAG 使用规则/检索回退

## 已实现

- 患者特异性建模工作台与交互式压力/流量波形
- 四肢 SBP/DBP、心率、身高和体重输入
- 两种初始 Mask 输入：直接上传二值 NIfTI，或运行用户提供的 CTA 分割代码
- 自动中心线、物理半径、分支拓扑、VTK/JSON/CSV 输出
- 中文/英文患者 CSV/XLS/XLSX 自动识别与 ECG CSV/DICOM Waveform 心率提取
- 线性化 1D 血管网络 + Windkessel 末端边界
- 用户名注册、Argon2id 密码哈希、Access/Refresh HttpOnly Cookie
- SQLite 病例/任务/仿真/知识库记录
- 本地大文件流式上传与结果归档
- OpenAI-compatible 大模型接口与证据约束 RAG
- RTX 4090 CUDA/CuPy 影像计算

## 第一次安装

把源码解压到固定根目录：

```bash
mkdir -p /mnt/sda/yuyue/project
cd /mnt/sda/yuyue/project
# 将本压缩包内容完整放到这里
bash scripts/setup-local.sh
```

然后编辑：

```bash
nano /mnt/sda/yuyue/project/.env
```

至少修改 `ADMIN_PASSWORD`。启动：

```bash
cd /mnt/sda/yuyue/project
/mnt/sda/yuyue/project/scripts/start-local.sh
```

查看状态：

```bash
/mnt/sda/yuyue/project/scripts/status-local.sh
```

V6 启动脚本会自动检查前端构建是否缺失或落后于源码；需要时自动执行生产构建。Web 或 API 若在启动阶段退出，终端会直接打印对应日志尾部并返回失败，不再显示误导性的启动成功信息。

V7 已将本地后台队列与工作台结果区域连通：登录后会自动恢复最近任务、显示实时进度，并在成功后加载 1D 压力/流量波形、中心线质量摘要和受鉴权保护的结果下载入口。

V8 要求先登录或注册再进入工作台，并增加可重新打开的历史任务列表。工作台中的生理数据改为完整任务实际输入的只读视图，压力/流量图只加载 `solver_1d.py` 输出，不再混用早期工程演示模型。

V9 修正 SQLite UTC 时间在浏览器中的解释方式，历史任务统一显示北京时间；模型流水线指示器已接入后台真实进度，能够区分等待、运行、完成和失败。

V10 将所有波形和摘要严格绑定到当前 SUCCESS 任务，杜绝运行中的新任务沿用旧结果；同时接入真实 NVIDIA GPU 状态，并将固定 Copilot 文案改为可展开的动态规则摘要。边界指标现表述为 mmHg 数值一致性残差，不再作为准确率展示。

停止：

```bash
/mnt/sda/yuyue/project/scripts/stop-local.sh
```

浏览器访问：

```text
http://服务器IP:3000/
```

完整步骤见 [本地部署文档](docs/deployment.md)。

## 建模闭环

```mermaid
flowchart LR
    MASK[已有二值 Mask] --> CL[中心线与拓扑]
    CTA[DICOM + seg + OOKI] --> SEG[CTA 分割]
    SEG --> CL
    CL --> N1[1D 弹性血管]
    BP[四肢血压与心率] --> WK[Windkessel 拟合]
    N1 --> SIM[血流仿真]
    WK --> SIM
    SIM --> AI[AI 解释与报告]
```

## 核心实现

| 文件 | 用途 |
|---|---|
| `server/vendor/cta_frangi/` | CTA 分割代码（环境变量适配） |
| `server/medflow/centerline.py` | Mask → 骨架、分支、半径和有根网络 |
| `server/medflow/physiology.py` | 患者 CSV/XLS/XLSX 与 ECG 心率/RR 解析 |
| `server/medflow/solver_1d.py` | 线性化频域 1D 血流网络求解器 |
| `server/medflow/twin_pipeline.py` | 双输入预检、完整任务编排和结果保存 |
| `server/medflow/tasks.py` | 本地后台任务队列、日志和状态 |
| `server/medflow/storage.py` | `/mnt/sda/yuyue/project/data/storage` 本地文件存储 |
| `server/medflow/llm.py` | 结构化工作流与证据约束解释 |

## 文档

- [系统架构](docs/architecture.md)
- [普通用户部署](docs/deployment.md)
- [API 示例](docs/api.md)
- [模型范围](docs/research-model.md)
- [输入文件格式](docs/input-formats.md)
- [安全设计](docs/security.md)
- [简历表述](docs/resume.md)

## 工作台状态说明

生产工作台默认不展示演示病例或演示计算结果。首次登录时病例、CBSP/CO/MAP、波形、血管网络和 GPU 利用率均为空/待检测；真实文件输入、建模任务和后端仿真成功后才逐步显示结果。右上角“导入 CTA / Mask”按钮已连接真实文件选择器，不再是纯视觉按钮。

## 登录与远程访问（V4）

建模数据按用户隔离，因此上传、建模和仿真仍要求登录；区别是现在登录只需要完成一次。未登录时工作台保持可浏览状态，但患者文件输入会显示“登录后选择文件”。点击“导入 CTA / Mask”会进入登录页，登录成功后自动返回工作台对应位置。

在校外通过 VPN + SSH 转发时，可以继续使用本机 `localhost:3001` 映射服务器 `127.0.0.1:3000`。前端会同时使用 HttpOnly Cookie 和当前标签页的 Bearer 会话作为鉴权通道，避免反向代理/端口转发链路下出现重复登录。
