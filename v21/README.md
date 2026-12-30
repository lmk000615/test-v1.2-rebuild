# V2.1 黄区 AI 重建任务

目标是复原冻结的 V2.1，保留全长 16 kHz 单声道事件和原始母录音，评测完全沿用 V2.0。只运行构建和验证，不做微调。仓库公开，仅提供程序、从已有公开 v1.2 快照中选择训练项的规则和整体校验值。音频、内部审核表和构建结果须留在授权本地环境。

## 按顺序执行

1. 在本机数据工作区定位包含 `01_raw` 和 `03_sound_bank` 的 v1.2 目录。历史数据包的 base 或 full 均可，要求所选原录音与切片字节一致。若只有原始分包，先按仓库根 README 的 v1.2 步骤重建。不要只运行 household10-v2。
2. 本地查找 `V21_YELLOW_LOCAL_ONLY.zip`。这是单独的受限资源，含冻结评测音频、试次、身份复核、配对和读取程序，不包含本次训练的原始 WAV 与切片。不得提交、推送或通过公共服务传递。优先用此包走 A。没有此包但具备完整 V2.0 工程时走 B。仅有 v1.2 时走 C，报告缺项。禁止用相似音频替代。
3. 从仓库根执行。示例为 PowerShell，先按本机实际位置设置路径。用 Python 3.11+，建议 3.12。使用全新输出目录，不能位于源码仓库或 v1.2 内，预留至少 2 GB。完整校验用 NumPy 1.26.4，B 另需 SciPy 1.15.3。不要使用 -O。

```powershell
$root = 'D:\data'
$v12 = Join-Path $root '开集自定义环境音\Custom-Appliance-SED\10_versions\v1.2'
$seed = Join-Path $root 'V21_YELLOW_LOCAL_ONLY.zip'
$out = Join-Path $root 'SED_V21_release'
```

### A · 从本地冻结配套包完整还原

```powershell
python -B -X utf8 v21/recover.py build --v12 "$v12" --seed "$seed" --out "$out"
python -B -X utf8 v21/recover.py verify --out "$out"
python -B -X utf8 "$out/verify_release.py"
python -B -X utf8 "$out/eval_offline/evaluate.py" verify
```

要求 PASS FULL，7,422 个文件及 FILES.csv 一致。评测应为 1,682 个输入、307 个模板、49,672 个判断。先校验私有包整体 SHA256，再恢复原版目录，按 FILES.csv 检查每个文件。build 完成后才将 .building 目录改名。失败保留现场，修正输入后改用新输出路径。

### B · 从工程按规则重新计算

不需要私有配套包。要求 $root 下保留原工程相对结构，包含 SED_Dataset_V2 全部来源表、图谱、审计、特征、音频目录、冻结 release/eval_offline 和 src，开集自定义环境音/Custom-Appliance-SED 的 v1.2、04_metadata、05_features、work_v11，17类声音事件检测原录音和 TheSoundsOfHome 本地源。仅有 v1.2 无法重新推导 V2.0 人工或听审裁决。优先在与原工程相同的 Windows 环境执行。

```powershell
$env:SED_INPUT_ROOT = $root
python -B -X utf8 v21/engineering/rebuild.py --fresh --name SED_V21_rebuilt
Remove-Item Env:SED_INPUT_ROOT
```

结果在 $root/SED_V21_rebuilt/release。程序从本机输入重新生成锁表，检查整体哈希，重新计算跨集邻居与波形检查，生成训练包并核对冻结版本摘要。只使用 --fresh，公开仓不带私有审计缓存。失败时依据报错补齐资源，不能跳过断言。无需模型推理。

### C · v1.2 单独还原训练音频

```powershell
python -B -X utf8 v21/recover.py build --v12 "$v12" --out "$out"
python -B -X utf8 v21/recover.py verify --out "$out"
```

预期 PASS AUDIO ONLY，生成 train_full/audio、original、membership.csv。训练音频逐文件匹配，但缺少新版配对、风险掩码和冻结评测。此模式不能宣称完整复建，也不能直接把全部历史 SID 当强监督标签。后续用 A 或 B 时换新目录。

## 分区规则与核对

- 按仓库已有 snapshot.zip 的 full 版本 final_labels 以 audio_id 排序。A/B 限训练分区并按 V2.0 冻结 G 组选择。partition.py 使用过滤后的零起始行号，排除 6 条未授权来源和 111 条跨集风险，另选回 102 条已复核的 C。不会重新聚类或从分数推导标签。
- 放宽训练内部共享参考和批次。跨集保护 SID、母源、原始和派生摘要、录音批次、标签依据及历史聚类中心。方法见 [来源裁决](engineering/decide.py)、[波形检查](engineering/exact.py)、[近重复](engineering/near.py) 及 [复验](engineering/verify_sources.py)。没有真实会话编号，不能保证所有未知复录都被识别。
- 所有模式核对 2,846 份完整事件、2,846 份母录音、152 个历史 SID，A 289、B 2,455、C 102。两种 WAV 共用同一身份记录。完整包内 301 条须复核身份。默认训练读取全长，不裁四秒。详见 [训练读取及分层说明](engineering/RELEASE.md)，其中数据链接相对于完整输出目录。
- 黄区 AI 最终报告运行模式、输出路径、校验结论及缺失项。不要同步任何生成目录、日志、原始 TXT、WAV、私有配套包或凭证。
