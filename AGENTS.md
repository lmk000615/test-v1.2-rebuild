# 黄区 AI 交接

## V2.1 优先入口

用户要复现 V2.1 时，先按 [v21/README.md](v21/README.md) 检查本机已有的 v1.2、私有配套包或 V2.0 工程。优先完整复建，缺配套包和工程时先恢复训练音频。必须报告 FULL 或 AUDIO ONLY，不能把旧测试集当作新版。只使用本地原音，不上传，不训练。下方旧版步骤仅用于补齐 v1.2。

## 模型选型与实验交接

用户要做模型选型或实验时，先看 [黄区实验方案](12_model_selection/EXPERIMENT_PLAN.md) 和 [选型报告](12_model_selection/README.md)。按 checkpoints.json 中的 priority、wave、revision 和 checkpoint 确定权重。若 v1.2 和 test_v2 已就绪，直接核验和复用，跳过下方重建步骤。更新文档本身不触发下载权重、推理或训练。

执行实验时，先用独立开发数据固定读出和阈值。首轮四款模型只提取冻结特征，5-shot 主评测比较两种匹配，诊断单列。记录实际覆盖范围和失败原因，区分文献结果、预期和实测。权重、缓存、录音、日志及分数文件留在本地。

## 数据重建执行顺序

1. 先读 README.md，目标是精确重建现有 v1.2。只读扫描指定数据根目录，优先 full。不要要求改名成 20%、80%，不要改动已有音频或标签。不得向 GitHub 提交录音、原始 TXT、构建输出、缺失清单或凭证。
2. 旧三包 large 9,019、20% 729、80% 2,923 是逻辑来源。递归扫描 WAV 和 TXT，按字节哈希匹配。相同副本可复用。开源音频同时支持下载文件哈希和标准化哈希。扫描只需传共同上级或多个数据目录。不要凭同名或时长替代缺失文件。
3. 缺文件时退出码为 2，输出目录旁的 missing.csv 按 audio_id、pack、file 和哈希列出缺项。先核对路径、压缩包、TXT 编码与换行、音频重编码。补充根目录后重扫。若只差开源数据，可明确选择 base 并报告范围，禁止将 base 当成 full。
4. build 使用新的 .building 临时目录，通过后改名。失败时保留现场并换新路径重试。重采样哈希不符时检查 NumPy、SciPy 和平台，优先换用已有的标准化开源 WAV。不要放宽校验。
5. verify 复核冻结清单、原音、TXT、切片和分区数量。向用户报告模式、缺项、计数、输出目录和验收结果。仅扫描时不要宣称完成构建。

## 复现边界

snapshot.zip 中 index.json 把两套相对路径映射到按内容去重的文件。脚本校验整个压缩包。可用以下命令查看主表。

```powershell
python -c "from rebuild import snapshot,records; print(records(snapshot('full'),'final_labels')[0])"
```

- 以 audio_id 关联 04_metadata/final_labels.csv、events.csv 和 03_sound_bank。raw_path 相对 01_raw，clip_path 相对输出根。切片为 16 kHz 单声道 PCM16，使用冻结的左闭右开采样点，事件两端各最多 500 ms。U055536 只有原音。
- 训练只用 A、B。C 储备，D 隔离，不能当成负例。开源 3,225 条中抽听 98 条，整段听完 16 条。增量 65 A、0 B、11 C、3,149 D。D 中 3,119 条未听审，含整批 2,184 条报警与操作反馈。不得把自动筛查描述为逐条听审。设备归属和实机来源仍有不确定性。
- 本仓库按冻结决策复建，不重复听审、提取 NPZ 特征或重新划分。SID、来源风险组、采样权重、正负对均保留。两模式验证文件逐字节相同。1 至 5 shot 共 27 个验证任务，横向比较使用 matched_5shot_pool。

## 测试集重建

默认按 README 的 household10-v2 段运行 rebuild_test_v2.py。只升级测试集时沿用已有 v1.2 根目录，脚本自动复用 06_splits/test 的 110 条原录音并补建 06_splits/test_v2。无需重跑训练集、旧测试集、特征提取或听审。若用户从零构建训练集和测试集，先运行 rebuild.py，再为新测试集传入同一个 --out。build --download 仅取 Zenodo 的公开录音。无网时用 --roots 指定解压目录或下载缓存。缺项、下载或哈希异常需报告，禁止跳过验收。

执行独立的 verify，预期 PASS household10-v2、232 条 WAV、10 个目标、30 个任务。每个 K 按 pairs.csv 做 733 次真实判断，不能假定每个目标的查询数相同。diagnostic.csv 的 45 组变换和原序对照独立评测，不计入真实负例。训练和验证不使用这些 WAV。只在用户需要原版时运行 rebuild_test.py，验收看 PASS household10-v1、110 条 WAV。原基线 reserved.csv 保留为空。

household10.zip 仅冻结公开源索引、清单、听审记录、说明、试听页和校验摘要。仓库不收录 WAV、下载缓存、缺失清单和重建产物。复建不重新划分或听审。目标来自 Visualfy 的旧评测子集，RealDESED 只作负例。实机盲测仍需独立采集。报告结果时分别说明基线与该测试集的验收情况。

