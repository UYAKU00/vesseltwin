# 系统架构

VesselTwin AI 是患者特异性血管结构、生理参数、仿真任务和结果版本的科研管理平台。本版本面向无管理员权限的固定服务器部署，根目录固定为 `/mnt/sda/yuyue/project`。

```mermaid
flowchart TD
    BROWSER[浏览器] --> WEB[Next.js :3000]
    WEB --> API[FastAPI :8000]
    API --> DB[(SQLite)]
    API --> FILES[(本地文件存储)]
    API --> TASKS[进程内后台任务队列]
    TASKS --> GPU0[GPU 0 CTA 分割]
    TASKS --> CPU[中心线 + 1D 求解]
    API --> LLM[可选 OpenAI-compatible LLM]
    GPU0 --> FILES
    CPU --> FILES
```

## 本地运行组件

| 组件 | 实现 | 路径/端口 |
|---|---|---|
| Web | Next.js | `0.0.0.0:3000` |
| API | FastAPI/Uvicorn | `127.0.0.1:8000` |
| 数据库 | SQLite | `/mnt/sda/yuyue/project/data/vesseltwin.db` |
| 上传与结果 | 本地文件系统 | `/mnt/sda/yuyue/project/data/storage/` |
| 临时任务目录 | 本地文件系统 | `/mnt/sda/yuyue/project/data/jobs/` |
| 后台任务 | Python `ThreadPoolExecutor` | API 进程内，默认 1 worker |
| CTA GPU | CuPy + NVIDIA driver | GPU 0 |
| LLM | OpenAI-compatible，可选 | 可远程 API 或 GPU 1 本地服务 |

## 数据流程

1. 用户注册并创建脱敏病例。
2. 选择直接上传 Mask，或上传 DICOM + seg + OOKI 运行 CTA 分割。
3. 文件通过 FastAPI 流式写入本地 `data/storage/uploads/`，不先读入整文件内存。
4. 后台任务从本地存储复制输入到独立 `data/jobs/<任务ID>/` 工作区。
5. Worker 自动识别四肢血压/身高体重表格（CSV/XLS/XLSX），解析 ECG，并生成二值 Mask、中心线、半径/拓扑、生理参数报告和 1D 仿真结果。
6. 结果复制到 `data/storage/results/<用户>/<病例>/<任务ID>/`。
7. SQLite 记录病例、任务状态、日志、仿真结果和知识库元数据。
8. 大模型只基于工具白名单、结构化结果与检索证据生成解释；未配置 LLM 时使用确定性回退。

## 为什么取消外部服务

原架构使用 PostgreSQL/pgvector、Redis/Celery、MinIO 和容器编排，适合多节点或多人并发服务，但对当前固定的双 RTX 4090 科研服务器而言增加了管理员权限和运维成本。

当前版本改为 SQLite + 本地文件系统 + 单进程后台队列，主要目标是：

- 普通用户即可部署；
- 所有运行数据都落在 `/mnt/sda/yuyue/project`；
- 降低大影像任务与多服务并发造成的内存竞争；
- 保留后续迁回 PostgreSQL/对象存储/分布式队列的接口边界。

## 数据表

| 表 | 内容 |
|---|---|
| `users` | 用户名、Argon2id 哈希、角色、状态 |
| `cases` | 脱敏病例号、基础信息、所有者 |
| `simulations` | 输入、模型版本、波形和参数结果 |
| `workflows` / `tasks` | 工具 DAG、状态、日志和结果 |
| `knowledge_chunks` | RAG 文本、元数据和 JSON embedding |

SQLite 版本的 RAG 相似度由 Python 计算，适合当前科研原型的小规模知识库；如果未来扩展到大量文档或多人并发，再迁回专用向量数据库。

## 前端构建边界

原始站点模板中保留了 Cloudflare Worker、D1 和 Vinext 示例目录，但当前服务器版前端实际运行时只使用 Next.js。`tsconfig.json` 因此仅检查 `app/`、`components/`、`hooks/`、`lib/` 和 Next.js 生成类型；`db/`、`worker/`、`examples/`、`build/`、Vite/Drizzle 模板不会参与生产构建。业务数据库统一由 FastAPI 后端访问 `/mnt/sda/yuyue/project/data/vesseltwin.db`。

## 前端真实状态原则

当前工作台不再内置 `Case 1002`、固定 CBSP/CO/MAP、固定波形、固定血管段或固定 GPU 利用率等演示数据。用户刚登录时保持未选择病例状态：指标显示 `--`，图表和网络显示空状态，生理参数输入为空。

只有真实操作才改变状态：

1. 右上角“导入 CTA / Mask”会真正打开文件选择器；`.nii/.nii.gz` 自动进入“已有 Mask”模式，`.zip` 自动进入“运行初始分割”模式，并同步到右侧输入区。
2. 完整建模任务提交成功后才显示任务 ID 和“建模中”状态。
3. `/api/v1/simulations` 返回真实结果后才展示 CBSP、CO、MAP、边界拟合误差和压力/流量波形。
4. 后端不可用或仿真失败时保持结果为空并显示错误，不再回退到前端公式生成的演示数据。
5. GPU 卡片在接入真实 NVML/nvidia-smi 监控 API 前只显示 `--`，不显示伪造利用率。

因此前端遵循“无输入 = 无病例数据；无计算 = 无计算结果；所有显示值必须可追溯到数据库、任务或数值求解结果”的原则。

## V4 登录会话架构

```text
未登录工作台
   ↓ 受保护操作
/login?next=原工作台位置
   ↓
FastAPI 登录
   ├─ HttpOnly Cookie
   └─ Access Token（当前标签页 sessionStorage）
   ↓
自动返回工作台
   ↓
/auth/me 恢复用户状态
   ↓
上传 / 建模 / 仿真统一鉴权
```

该设计重点适配校内服务器通过 VPN + SSH 本地端口转发访问的使用方式。


## V5 生理数据表解析

患者四肢血压与身高体重输入支持 CSV、XLS、XLSX。任务工作区即使将输入复制为 `inputs/patient.csv`，解析器仍通过文件头识别 OLE2 XLS 或 Office Open XML XLSX；普通文本表格则自动尝试常见编码与分隔符。
