# 黄区交接 · V2.3 声音身份训练

[详细策略](STRATEGY.md) · [11 款模型与参数表](layers.csv) · [可视化预览](preview.html) · [模型锁](models.json) · [训练配置](plans.json) · [数据分包清单](pack/index.json)

只使用这次拉取的 V2.3 数据。当前交付的是训练方案、程序、可恢复的冻结音频和试次。尚无 V2.3 模型分数。预览页下载后离线打开，切换模型查看结构和拟训练位置。黄区执行后用工作目录内的实际报告。

## 交给黄区 AI 的指令

> 阅读仓库 AGENTS.md 和 v23/README.md、STRATEGY.md。开始 V2.3 黄区实验。定位已有 v1.2/01_raw 和模型 runtime，使用独立 CUDA 环境和仓库外的全新工作目录。先校验数据与全部权重，再完成 11 份冻结基线，之后才执行 main 的 33 次适配和复测。保留断点、监控日志并报告真实进度。开发集按策略选型，必要时补做消融与末层 LoRA。记录选型理由后才生成最终报告。不动旧数据，不用专项或留出挑模型，不上传本地结果。

## 从 git pull 到开始训练

仓库根目录执行，使用 Git、Python 3.12 和独立的 GPU 环境。先按黄区驱动及镜像情况安装匹配的 CUDA 版 torch 2.9.1、torchvision 0.24.1、torchaudio 2.9.1，再装下列依赖。建议工作盘至少空出 20 GB，另计 Python 环境。程序单卡串行，默认单窗前向，遇 CUDA 不可用直接停止。Linux 与 PowerShell 均可将示例路径替换为本机路径。已有模型目录指含 models/、pretrained/、efficient/ 的 runtime 目录本身。指定既有路径时下载程序只补缺失资产，若既有库需保持只读，先复制到独立工作区。无现成权重时去掉 `--runtime`，默认使用工作目录下的 runtime。

~~~sh
git pull --ff-only origin main
python -m pip install -r v23/requirements.txt
python -c "import torch; print(torch.__version__,torch.version.cuda,torch.cuda.is_available()); assert torch.cuda.is_available()"
python -B v23/test_contract.py
python -B v23/test_score.py
python -B v23/launch.py --work "/data/SED23" --v12 "/data/v1.2" --runtime "/data/SED23/runtime" --stage all
~~~

最后一条依次完成还原、校验、权重准备、11 个基线、全部主训练和复测，产生 `development.html`。以黄区任务调度系统保存标准输出和错误输出，并记录仓库提交号、GPU、驱动、pip freeze。网络断开或工作进程退出后重跑同一命令。默认不自动展开留出结果。若只执行数据交接，用 `--stage data` 即可，不加载模型。只做数据恢复时只需 Python 3.12 与 `cryptography==46.0.5`。

- **数据**。首次运行用 `--v12` 指向已还原的 v1.2 或其 01_raw。也可以指向包含同样三份原始 WAV 的完整原始资料根目录。按文件字节数和 SHA-256 命中，无须规定文件名。三个内部文件只用于本地解包，不会作为额外训练样本。若资料不完整，从项目负责人取得离线备份 V23.key，用 `--key "/private/V23.key"` 替代 `--v12`。之后只要 `--work` 不变即可。不要把密钥、母录音或解包后的数据提交到 Git。
- **模型**。11 份公开权重合计 4,628,640,083 字节，未重复存到 Git。联网机按固定 URL 下载并校验，断网黄区需预置同一 runtime，并加 `--offline`。若黄区禁止外网，可在能访问官方发布站的机器上执行 `python v23/weights.py --runtime "/transfer/runtime"`，通过可用的内部文件通道传整个 runtime，保留两个上游仓库的 .git，再离线核验。禁止换成同名其他权重。所有源码、权重和素材仍受各自原条款约束。
- **边界**。`--stage prepare` 只恢复并校验资源。`before` 完成基线和缓存，`after` 只训练与复测。`after` 会逐一检查 11 个模型的完成标记、评测摘要、数据与代码指纹。缺任一项就中止。`--ids 2,9` 可拆开任务，不会跳过全体基线检查。首次恢复和资源准备只运行一次。建议默认串行。分卡时先 prepare，分配互不重叠的 ID，各进程用 CUDA_VISIBLE_DEVICES 绑定单卡，阶段结束后汇总报告。勿让两个任务同时写相同模型。
- **断点**。特征每 64 条独立保存，完成种子自动跳过。中断的种子从头重跑。若已完成数据或权重的哈希不符，查清来源，在新工作目录重建，不修改验收标准。不要中途换脚本、卡类型、批量或版本。默认 `--batch 1`，更大编码批量会试验两条训练事件的批量一致性，若不满足使用新目录回到 1。模型训练四元组数不因该参数改变。

## 后续执行顺序

~~~sh
python -B v23/launch.py --work "/data/SED23" --stage report
python -B v23/launch.py --work "/data/SED23" --stage after --mode nohard --ids 2,9,1,11
python -B v23/launch.py --work "/data/SED23" --stage after --mode roots --ids 2,9,1,11
~~~

报告默认含主方案和已运行的对照。按策略使用开发集挑选是否追加 tail。下方以 2 为命令格式示例，换成开发阶段实际选定的 ID。tail 需与主实验相同的原始 runtime，全部 33 次主实验完成后开放。若不满足选择条件就跳过。在工作目录内记录开发集选型理由后执行 final。

~~~sh
python -B v23/launch.py --work "/data/SED23" --runtime "/data/SED23/runtime" --stage after --mode tail --ids 2
python -B v23/launch.py --work "/data/SED23" --stage final
~~~

- `runs/<id>/pre` 和 `runs/<id>/s<seed>/post` 含 summary.json、scores.csv、per_target.csv、done.json。种子目录保留 history.csv 和 adapter.pt。附加方案位于 `runs/<id>/<mode>/s<seed>`，tail 还要匹配主头并保存 lora.pt。
- `development.html` 仅展示校准与开发。`final.html` 包含实录留出和五个专项，生成后不再按这些分数重选模型。可交互查看各 K、阈值策略、模型结构、训练动态、误接受、召回、域别差异和成本，并导出当前表。预览中空白代表尚未测量。
- [inspect_layers.py](inspect_layers.py) 可对已有资产重新导出逐参数清单。使用 `--runtime PATH --out PATH.csv`，支持 `--ids`。默认仅 CPU 加载，不执行前向。

## 数据复建与验收

按项目原始提示音、公开增补和少量门铃、电话、报警等相邻音型重新听审。隔离评测来源、去重、按感知重划身份，对争议负关系加 mask。由审核后的母本模拟通道、设备频响、衰减、混响、遮挡和噪声，保留母本与具体增强参数。每个正式音频有 AI 直接听审记录。排除 ADL 和旧传播监督。完整建设依据、限制、逐条听审和归属在还原目录的 REPORT.md、sources.csv、audit/direct.csv 和 audit/attribution.csv。来源表移除机器绝对路径前缀。原报告中原工程的试听页、工作目录和早期审计相对链接仅供溯源，传输包聚焦训练与评测。

`pack` 包含完整音频，无需重新合成。19 个独立 AES-GCM 分包保存压缩快照，预留独立密钥恢复路径。已有本机原料经 SHA-512 与 HKDF 派生包裹密钥。持有对应三份相同原音的人也能还原，因此应按内部资料管理。没有传递任何明文密钥。恢复到临时目录后检查分包、快照、文件清单、PCM、格式、重复项和评测数量，全部通过才改名。`inventory.json` 校验本次分发内容，`frozen_release.sha256.csv` 仅用于原版溯源，二者范围不同。

|还原内容|通过条件|
|---|---|
|train.csv、negative.csv、audio/|3,364 + 40 条 WAV，76 个目标 SID，192 个母本，67 组依赖|
|sids.csv、hard.csv、relations.csv|35 个精确困难对，2,850 个 SID 组合，禁止跨 mask 扩负|
|augmentation.csv、acoustics/augment.py|3,172 组母本、参数及原始 PCM 摘要|
|dataset.py、common.py|本版原生读取器，独立正负对采样|
|eval/catalog.csv、eval/release/|2,243 条音频、6 个评测目录、8 个域、123,984 个试次|

如需独立验证增强方式，执行下列命令。使用锁定 NumPy 和 SciPy，根据母本、profile、seed 逐条在内存中重算增强并严格比对 PCM，不改文件。平台浮点差异应如实单列，始终使用快照内的冻结 WAV。此包能还原验收后的训练集，并可从母本重算增强。原始候选全库与被淘汰录音未分发。

~~~sh
python -B v23/restore.py --data "/data/SED23/data" --rebuild-check
~~~
