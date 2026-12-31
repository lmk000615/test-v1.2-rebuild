# 家电提示音 · 黄区数据与模型实验

**V2.3 当前入口**　[运行与 AI 交接](v23/README.md) · [11 模型训练策略](v23/STRATEGY.md) · [交互报告预览](v23/preview.html) · [逐层参数](v23/layers.csv)

本版提供 19 个加密快照分包。使用当地 v1.2 原料或独立恢复密钥重新得到 3,404 条训练音频和 2,243 条冻结评测音频。训练程序要求先完成全部基线，再训练并复测。权重优先复用本地缓存。下文均为旧版本资料。

## test v1.2 · 黄区离线重建

**V2.1 黄区 AI 请先读 [全长训练集重建入口](v21/README.md)**。使用本地 v1.2 可重建 2,846 对原录音和事件 WAV。完整复现还需要地区内的冻结评测与审核资源。旧 household10-v2 与 V2.0 评测包不可互换。

[AI 交接与验收](AGENTS.md) · [重建脚本](rebuild.py) · [冻结清单](snapshot.zip)

从黄区本地文件恢复录音、切片、标签、声音身份、训练采样表、验证任务和试听页。[新版测试集](#household10-v2) 与[原版测试集](#household10) 均可单独构建。仓库不含录音、原配 TXT、模型、特征缓存或训练结果。

## 模型选型与实验方案

已有 v1.2 和 household10-v2 的环境拉取更新后直接看 [黄区实验方案](12_model_selection/EXPERIMENT_PLAN.md)，不需要重建数据。先冻结 ATST-Frame Strong、EfficientSED、BEATs Strong、Dasheng-Base，按 5-shot 比较均值余弦和保序匹配。根据独立开发集表现筛选精度和端侧候选，再决定微调范围。

[10 款模型选型依据](12_model_selection/README.md) · [权重索引](12_model_selection/checkpoints.json) · [模型清单](12_model_selection/模型清单.csv) · [离线交互表](12_model_selection/模型选型.html)

交互表在本地浏览器打开。仓库提供实验设计、权重版本和来源，未附模型权重或推理、训练代码。公开论文成绩与本项目实测结果分开记录。

<a id="household10-v2"></a>
## 更新到 household10-v2

已建好 v1 的黄区环境可直接增量更新。在本仓库根目录运行下面的命令，把两处 `./v1.2` 换成原数据集根目录，即包含 `06_splits` 的目录。首次使用建议 Python 3.12 并运行 `python -m pip install -r requirements.txt`。训练集、验证集和原版测试集保持不变。

~~~sh
git pull --ff-only origin main
python rebuild_test_v2.py build --download --out ./v1.2
python rebuild_test_v2.py verify --out ./v1.2
~~~

验收看 `PASS household10-v2`，共 232 条 WAV、10 个目标、30 个任务。使用新目录 **`06_splits/test_v2/`** 下的 `试听.html`、`5shot.jsonl`、`test.csv`、`pairs.csv`、`diagnostic.csv` 和 `score_pairs.py`。评测程序需切换到这个目录。录音路径依然相对 --out。使用新脚本时无需先运行旧脚本。

- [重建脚本](rebuild_test_v2.py) 会自动查找同一根目录的 `06_splits/test`、`06_splits/test_v2` 和旧版同名缓存。已有 v1 可复用 110 条 WAV，新增 32 份公开源文件约 48 MB。从空目录构建约 76 MB。通过 HTTP Range 按需取 [Visualfy](https://zenodo.org/records/3689288)、[RealDESED](https://zenodo.org/records/20056072) 和 [FSD50K](https://zenodo.org/records/4060432) 的 ZIP 成员。默认缓存为输出目录旁的 `v1.2.household10-cache`。下载中断可以重试，已核对的文件会保留。
- 离线服务器可用 `python rebuild_test_v2.py build --roots ./old-v1/06_splits/test ./v1.2.household10-cache --out ./v1.2`，将两个输入路径换成实际存在的目录。若只传缓存，需确保原测试集在 --out 下或缓存含全部 142 个原始文件。把 build 改为 scan 可先检查输入缺项。缺项时返回 2，在输出目录旁写入 `*.test_v2.missing.csv`，补齐后再运行 build、verify。异版输出拒绝覆盖。
- [冻结包](household10-v2.zip) 保存元数据、公开源索引、听审记录、页面、评分脚本和诊断变换参数，由脚本自动读取。90 条诊断 WAV 由 20 条正查询按冻结的采样点、块顺序、填补区间、淡化长度在本机生成。校验会逐项检查全部音频与标签对应关系。

**评测变化**　每个 K 的真实判断由 600 对增至 733 对，保留旧 600 对，新增 40 对指定近似音及 93 对去重后的微波炉场景。每个目标的查询总数随重合情况变化，请按任务清单读取，避免写死 60。微波炉视图共 100 对，含 7 对已在近似音出现的组合。新增相似音含非家电提示，已在 test.csv 标注。另有 45 组变换与原序对照，仅用于诊断，不能混入真实拒识率。评分方法、逐条来源与授权说明见生成的 `06_splits/test_v2/README.md`。

<a id="household10"></a>
## 原版 household10-v1 · 10 个提示音的测试集

在仓库根目录运行，Python 3.12。将 --out 换成 v1.2 根目录，脚本自动追加 `06_splits/test`。已有训练集可直接补测，不用重建训练集。只做评测也能传入新目录。若之后要从零建完整训练集，请先用下方的 rebuild.py 建在空路径，再补测试集。

~~~sh
python -m pip install -r requirements.txt
python rebuild_test.py build --download --out ./v1.2
python rebuild_test.py verify --out ./v1.2
~~~

验收看 `PASS household10-v1`。打开 `06_splits/test/试听.html` 按 ID 试听。主清单为 `test.csv`，其中 clip_path 相对 --out。主评测用 `5shot.jsonl`，另有 `1shot.jsonl` 和 `3shot.jsonl`。项目冻结清单 [household10.zip](household10.zip) 只存元数据、说明、试听页面和公开源文件索引。请让脚本自动读取，勿将其当成音频包解压。

**下载与离线复建**

- --download 从 [Visualfy](https://zenodo.org/records/3689288) 和 [RealDESED](https://zenodo.org/records/20056072) 用 HTTP Range 读取所需 ZIP 成员，首次约 29 MB。缓存默认在输出目录旁的 `v1.2.household10-cache`，也可指定 --cache。可在有网络的黄区电脑下载，然后将缓存传到服务器，用 --roots 指定缓存。下载中断可重复同一命令，已校验的源文件可复用。
- 已有源文件时使用以下命令。传一个或多个解压目录即可，支持文件改名。Visualfy 需要原包的 pattern_sounds，RealDESED 需要 train.zip 和 test.zip 中选定的 10 条母录音。若代理不支持 Range，可自行下载官方压缩包并解压。也支持按最终 WAV 哈希复用旧副本。

~~~sh
python rebuild_test.py scan --roots ./Visualfy ./RealDESED --out ./v1.2
python rebuild_test.py build --roots ./Visualfy ./RealDESED --out ./v1.2
python rebuild_test.py verify --out ./v1.2
~~~

缺文件时退出码 2，具体源路径和 SHA-256 见输出目录旁的 *.test.missing.csv。可把 --roots 和 --download 连用，仅下载缺项。脚本先在内存核对全部输出，再写入缺少的文件。遇到异版文件拒绝覆盖。verify 不联网，检查字节、音频规格、注册查询隔离和任务数量。原 rebuild.py verify 只验收下方基线，test=0 对应实机盲测预留表 reserved.csv。

**冻结口径**

100 条 Visualfy 原 WAV 按 10 个音型分组，各 5 条注册、5 条正查询。另有 10 条厨房干扰，按整段 RealDESED 母录音重采样到 16 kHz，再用冻结采样边界裁到 4 秒。所有入选片段均已逐条 AI 听审，复建直接沿用结果。每个 K 的 10 个任务各有 5 条正查询、5 条指定相似音和 50 条其他负例。模型只接收音频，阈值在验证集上确定。

本版测家庭提示音匹配和拒识，目标音型未确认实机型号或独立触发次数。厨房场景仅为负例。它与 visualfy_pilot_v0.1 的 test 共用录音，不能当成两份独立盲测。权限、署名、每个音型的对照与计分说明见输出目录的 `06_splits/test/README.md`。

## 训练和验证基线

| 模式 | 输入 | 录音 | 切片 | 训练 A+B | 验证 A+B | 独立测试 | SID |
|---|---|---:|---:|---:|---:|---:|---:|
| full 默认 | 三包和开源增量 | 15,896 | 15,895 | 3,635 | 328 | 0 | 1,266 |
| base | 增补前三包 | 12,671 | 12,670 | 3,570 | 328 | 0 | 1,205 |

## 准备环境

在仓库根目录运行 PowerShell。建议 64 位 Python 3.12。离线环境可在同平台同 Python 版本的机器用 `python -m pip download -r requirements.txt -d wheels` 准备依赖，通过允许的渠道转入。已有环境可直接复用，只有开源原音需要重采样时才使用 SciPy。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --no-index --find-links .\wheels -r requirements.txt
```

## 完整版

原三包需要 WAV 和原配 TXT。开源增量可用最初下载的 3,225 个 WAV 或已标准化的 01_raw/OpenSource，开源 TXT 由脚本生成。请先解压。文件名和文件夹名可以不同。扫描依据为文件内容 SHA-256。将下列路径换成黄区实际位置，输出放在扫描范围外。

```powershell
$roots = @("D:\录音\原数据", "E:\公共音频")
$out = "D:\SED\test-v1.2"
& $py rebuild.py scan --roots $roots --out $out
if ($LASTEXITCODE -ne 0) { throw "请核对缺失清单" }
& $py rebuild.py build --roots $roots --out $out
if ($LASTEXITCODE -ne 0) { throw "构建未通过" }
& $py rebuild.py verify --out $out
```

## 只有原三包时

```powershell
& $py rebuild.py build --mode base --roots "D:\录音\原数据" --out "D:\SED\test-v1.2-base"
if ($LASTEXITCODE -eq 0) { & $py rebuild.py verify --mode base --out "D:\SED\test-v1.2-base" }
```

验收以 verify 输出 PASS 为准。在输出目录打开 08_reports/dataset_statistics.html 试听。训练入口为 06_splits/train/train.csv 和 sampling_weights.csv。详细说明见输出根目录 README.md、dataset_card.md。历史特征配置和诊断记录供追溯，重建不运行聚类或模型训练。开源许可与署名仍需逐条确认。

