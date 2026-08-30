# 输入文件格式

## 模式 A：已有 Mask

上传一个 `.nii` 或 `.nii.gz` 三维 NIfTI。所有非零体素会转成二值血管 Mask，并保留原始 spacing、origin 和 direction。Mask 不能为空；自动中心线前应确认它没有明显断裂、静脉误分割或大面积器官伪影。

## 模式 B：运行用户分割代码

必须同时上传三个 ZIP：

1. `dicom.zip`：可直接包含一个病例的 DICOM 文件，也可包含 `<case_id>/...`。
2. `seg.zip`：必须包含 `<case_id>.nii(.gz)` 和 `<case_id>_xiaotui.nii(.gz)` 两份 TotalSegmentator 多标签骨分割。
3. `ooki.zip`：必须包含算法配置列出的 16 个固定命名动静脉 NIfTI，包括 `aorta.nii.gz`、双侧髂动脉/静脉、锁骨下动脉、颈总动脉以及腔静脉等。

服务器会安全解压并预检文件，不接受路径穿越或符号链接。该模式不是“仅上传 CTA 自动完成所有分割”；TotalSegmentator 和 OOKI 掩膜是用户原始算法的先决输入。

## 四肢血压与身高体重表格

支持 `CSV`、`XLS`、`XLSX`。后端会根据文件真实内容识别格式，而不是只依赖扩展名；因此即使文件名为 `.csv`、实际内容为 Excel 工作簿，也会按真实格式尝试解析。

一行一个病例，推荐表头：

```csv
case_id,height_cm,weight_kg,left_arm_sbp,left_arm_dbp,right_arm_sbp,right_arm_dbp,left_ankle_sbp,left_ankle_dbp,right_ankle_sbp,right_ankle_dbp
1002,168,62,118,72,121,74,132,75,130,76
```

也支持“病例号、身高、体重、左臂收缩压”等常见中文列名。多行表格必须有可识别的病例号列，并与页面病例编号一致。CSV 支持逗号、分号、Tab 和竖线分隔，并尝试 UTF-8/UTF-8 BOM、GB18030/GBK、UTF-16 等常见编码。XLS/XLSX 默认读取第一个工作表。

## ECG

- CSV：至少包含时间列与一个信号列；时间单位为秒。
- DICOM：必须具有 `WaveformSequence`。

ECG 只用于检测 R 峰、RR 间期和心率，不会被当成主动脉入口流量。若没有超声/相位对比 MRI 等独立流量数据，求解器会根据身高、体重、脉压和心率估计心输出量，并在结果中给出警告。
