# CTA Frangi V5.2 Adaptive：上下身独立重算·内存安全版

本版本严格以用户上传的 `cta_frangi_v5_2_adaptive` 压缩包为基线。
它不会读取、裁剪或拼接任何 `output_ada*` 历史结果。

## 处理逻辑

1. DICOM、身体/骨掩膜、ooki、Frangi、评分和自适应阈值只计算一次。
2. 读取本病例双侧 `iliac_artery_left/right.nii.gz`，按物理坐标自动建立
   上身、下身和30 mm髂动脉重叠区。
3. 从强弱候选开始分成两条独立支路：
   - 下身：完整沿用附件原有的 `strict | relaxed`、只增不减补洞、
     1.8 mm腿部桥接及根归因；没有器官抑制参数。
   - 上身：执行同一套原始筛选和根归因，完成后才在明确语义器官及其
     2 mm边缘内删除低可信候选。
4. 器官清理后不再进行第二次“未接根删除”，避免删除一个连接点后把
   远处真实血管整段清空。
5. 上下身分别合并大动脉、分别修补完整网络，最后在髂动脉重叠区取
   并集。
6. 若下身或任一侧小腿几乎为空，程序直接拒绝保存，不产生“完成但没
   腿”的最终文件。
7. 第14步保持原“闭运算 + 三方向填洞投票 + 2.2 mm近邻约束”判据，
   但改为48层分块形态学和逐二维切片投票，不再创建全身float64距离图。
8. 进入第14步前显式释放已经不再使用的Hessian、梯度、score和支路
   删除质控数组，并在日志打印当前RSS与峰值RSS。

## 输入目录

```text
/mnt/sda/yuyue/project/data/segmentation-input/dicom/
    1002/                         DICOM
    1003/                         DICOM

/mnt/sda/yuyue/project/data/segmentation-input/
    seg/
        1002/1002.nii             TotalSegmentator多标签（骨+器官）
        1002/1002_xiaotui.nii
        1003/1003.nii
        1003/1003_xiaotui.nii
    ooki/
        1002/                     16个大血管NIfTI
        1003/
```

默认输出：

```text
/mnt/sda/yuyue/project/data/segmentation-input/dicom/output_ada_split_recompute_memory_safe/
```

## 先测试

```bash
cd /mnt/sda/yuyue/project/server

/mnt/sda/yuyue/project/.conda-env/bin/python \
-m unittest discover -s tests -v
```

## 只运行1003

```bash
cd /mnt/sda/yuyue/project/server

mkdir -p \
/mnt/sda/yuyue/project/data/segmentation-input/dicom/output_ada_split_recompute_memory_safe

nohup /mnt/sda/yuyue/project/.conda-env/bin/python -u -c \
"from cta_frangi.main import process_all_cases; process_all_cases(case_names=('1003',))" \
> /mnt/sda/yuyue/project/data/segmentation-input/dicom/output_ada_split_recompute_memory_safe/1003_run.log \
2>&1 &

echo $!
```

查看进度：

```bash
tail -f \
/mnt/sda/yuyue/project/data/segmentation-input/dicom/output_ada_split_recompute_memory_safe/1003_run.log
```

结束后检查关键统计：

```bash
grep -E \
'上下身自动分界|上身根归因后小血管|下身根归因后小血管|小腿小血管体素|左右小腿小血管|下身完整性检查|上身器官边缘删除|下身支路融合丢失体素|\\[内存\\]|完整网络修补后体素|最终完整血管结果' \
/mnt/sda/yuyue/project/data/segmentation-input/dicom/output_ada_split_recompute_memory_safe/1003_run.log
```

必须出现：

```text
下身完整性检查：通过
下身支路融合丢失体素：0
```

## 输出文件

```text
1003_01_upper_small_vessels_organ_cleaned.nii.gz
1003_02_lower_small_vessels_original_logic.nii.gz
1003_03_upper_organ_edges_removed.nii.gz
1003_04_iliac_overlap_qc.nii.gz
1003_05_small_vessels_upper_lower_merged.nii.gz
1003_complete_artery_small_vessels_no_large_veins_final.nii.gz
1003_adaptive_parameters.json
```

建议在Slicer中依次确认：

1. `_02_lower...`：应包含双侧完整腿部小血管。
2. `_03_upper_organ_edges_removed...`：应主要对应肾脏等器官轮廓，
   不应出现腿。
3. `_05_small_vessels...`：为本次同一流程重新计算后融合的小血管。
4. `complete...final`：最终小血管和保留大动脉。

## 与原压缩包的差异边界

除第14步的内存等价实现外，以下核心分割文件保持原上下身独立重算版
逻辑：

- `adaptive.py`
- `gpu_ops.py`
- `masks.py`
- `vesselness.py`

修改/新增内容只负责：

- 读取器官标签与双侧髂动脉；
- 建立上下身所有权；
- 将附件原第10～14步分别调用两次；
- 仅在上身根归因后清理语义器官边缘；
- 质量控制、输出和说明。

`components.py` 只改写 `repair_complete_vessel_network()` 的内存实现：
测试会将其与旧版全尺寸实现逐体素比较，结果必须完全相同。
