# API 使用说明

API 基础路径为 `/api/v1`，交互文档位于 `/docs`。

## 注册

```bash
curl -c cookies.txt -X POST http://localhost:3000/api/v1/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"username":"researcher01","password":"change-this-password"}'
```

登录、刷新、退出和当前用户分别为 `POST /auth/login`、`POST /auth/refresh`、`POST /auth/logout`、`GET /auth/me`。

## 创建病例

```bash
curl -b cookies.txt -X POST http://localhost:3000/api/v1/cases \
  -H 'Content-Type: application/json' \
  -d '{"case_code":"1002","sex":"female","height_cm":165,"weight_kg":58}'
```

## 工程演示仿真

```bash
curl -b cookies.txt -X POST http://localhost:3000/api/v1/simulations \
  -H 'Content-Type: application/json' \
  -d '{"case_id":"1002","physiology":{"heart_rate":72,"height_cm":165,"weight_kg":58,"left_arm_sbp":118,"left_arm_dbp":72,"right_arm_sbp":121,"right_arm_dbp":74,"left_ankle_sbp":132,"left_ankle_dbp":75,"right_ankle_sbp":130,"right_ankle_dbp":76}}'
```

响应包括 CBSP、CO、MAP、一个心动周期波形和 Windkessel 初始参数，并标记 `engineering_demo_not_clinically_validated`。

## 完整患者特异性任务

页面会先对每个文件调用 `POST /files/presign` 获取本机流式上传地址，文件写入 `/mnt/sda/yuyue/project/data/storage/uploads/`，再提交任务。已有 Mask 模式：

```bash
curl -b cookies.txt -X POST http://localhost:3000/api/v1/twin/jobs \
  -H 'Content-Type: application/json' \
  -d '{
    "case_id":"1002",
    "input_mode":"existing_mask",
    "mask_object_key":"uploads/researcher01/vesseltwin/mask.nii.gz",
    "patient_csv_key":"uploads/researcher01/vesseltwin/patients.csv",
    "ecg_object_key":"uploads/researcher01/vesseltwin/ecg.csv",
    "minimum_branch_length_mm":4.0
  }'
```

运行用户分割代码时将 `input_mode` 改为 `segment_cta`，并提供 `dicom_archive_key`、`seg_archive_key` 和 `ooki_archive_key`。对象 key 必须属于当前登录用户，服务端不会接受其他用户或任意服务器路径。

任务状态通过 `GET /tasks/{task_id}` 或 WebSocket `/ws/tasks/{task_id}` 获取。成功响应的 `result.artifacts` 给出 Mask、中心线、1D 波形和 manifest 的对象存储 key。

## 自然语言工作流

```bash
curl -b cookies.txt -X POST http://localhost:3000/api/v1/ai/workflows/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"为 Case 1002 提取中心线，建立1D血管网络，利用四肢血压拟合Windkessel边界并运行仿真"}'
```

工作流只能调用注册工具，仍需确认后提交到 `POST /tasks`。
