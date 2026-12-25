# 家电提示音预训练模型选型｜household10-v2

**决策建议**　首轮冻结 ATST-Frame Strong、EfficientSED fmn10 + TF256、BEATs Strong 和 Dasheng-Base 四款主干。若只能先接一款，优先 ATST-Frame。若能接两款，同时接 EfficientSED，尽早看到端侧小模型的代价。先训练一款精度候选和一款轻量候选的投影层，再按独立开发集收益决定是否解冻。

[交互对照表](模型选型.html)　·　[逐行资料 CSV](模型清单.csv)　·　[机器可读的权重索引](checkpoints.json)

这是一份面向环境音注册匹配的研究清单。已核对发表资料、GitHub 发布资产、Hugging Face 公开模型记录、配置及本地冻结清单。没有运行模型、实测手机性能或开展微调。没有找到这十个检查点在相同家电声音注册拒识协议下的公开排名。下列顺位表达项目优先级。

## 一　筛选依据

任务定义为用户录入 5 次同一个提示，后续在 4 秒窗口内识别同一完整音型。声音身份由可听模式决定。其他设备播放同样难以区分的提示时，不凭设备名直接标负。产品若接受半句、少一声或局部标志音，次数、缺失及节奏的判定也要相应调整。

- **先查能否拿到和微调。** 仅保留能定位到公开权重、能提取分类头前或帧级特征、有可训练实现的版本。GitHub 记录发布标签和具体文件名。HF 记录模型 ID 和完整 revision，黄区下载对应版本的必要配置及处理器。涉及自定义加载代码的模型先审阅并锁定版本。GitHub 的 MIT 标注指代码库，商业集成前单独核对权重、上游模型及数据许可。
- **先看时间信息，再看大类分类。** [Apple ICASSP 2023，第 3～5 节](https://arxiv.org/pdf/2305.02382)中，约 1.98M 的同架构学生模型由弱标蒸馏转向帧级伪强标后，通用标签 mAP 从 0.401 降至 0.254，但在其细粒度少样本任务上总体更好，长序列的相对增益更大。该研究支持保留时间轴的选型取向，不能据此推断在售 iOS 的实际模型。
- **比较能力需要同一协议。** 主要证据来自[五款编码器同配方研究的表 I、II](https://arxiv.org/pdf/2409.09546)和[轻量 SED 研究表 II](https://arxiv.org/pdf/2503.11373)。[MAEB](https://arxiv.org/abs/2602.16008)把成对判断、分类和检索分开。[POP-SED](https://www.isca-archive.org/interspeech_2026/kagoshima26_interspeech.pdf)显示背景处理会显著影响少样本原型匹配，实验对象为生物声，论文使用的 BEATs 版本也和本表不同。[COSED](https://arxiv.org/html/2609.30083v1)为时间建模提供了新的消融证据，但使用文本查询和弱标 ATST-F，未直接测试家电注册拒识。
- **控制重复投入。** 同一底座优先保留一个版本。五款来自 PretrainedSED 的模型在同样的强标蒸馏流程下训练，结构和读出不同，适合做对照，但错误可能相关。因此首轮只选其中两款。候选间优先比较时间细节、家庭场景迁移、端侧可用性和对已入选路线的补充价值。训练数据大、发布时间晚都不自动加分。

## 二　十款模型与加载入口

权重日期采用所选 GitHub 资产上传日或 HF 初期上传记录，不能等同于论文日期或确认的首次公开日。特别是 PE-A-Frame 的 HF 有 2025 年 10 月上传记录，其[论文](https://arxiv.org/abs/2512.19687)于 12 月公开。五个 Strong 版本指 2024 年 9 月的二次预训练权重，早于论文正式会议发表。下方参数为论文量级或 HF 完整张量约数。**十款主权重合计约 4.27 GB，首轮约 1.07 GB**，不含依赖、中间缓存、梯度和优化器。HF 的大小按 FP32 张量估算，不能当显存占用。

|顺位|权重与入口|上传月份|结构及训练|首要观察|
|---:|---|---|---|---|
|1|[ATST-F_strong_1.pt](https://github.com/fschmid56/PretrainedSED/releases/tag/v0.0.1)|2024-09|约 90M，帧级师生 Transformer，再做弱标和强标蒸馏|001/003 的顺序、006/007 的长短与次数|
|2|[fmn10+tf-256_advanced-kd-weak-strong.pt](https://github.com/theMoro/EfficientSED/releases/tag/v0.0.1)|2025-04|约 5M，帧级 MobileNetV3 加序列 Transformer，弱强标联合蒸馏|小模型是否能保留同频异节奏|
|3|[BEATs_strong_1.pt](https://github.com/fschmid56/PretrainedSED/releases/tag/v0.0.1)|2024-09|约 90M，离散声学标记预测，再做弱标和强标蒸馏|不同底声下的同类提示音误收|
|4|[mispeech/dasheng-base](https://huggingface.co/mispeech/dasheng-base)|2024-06|85.4M，频谱遮挡自编码，约 27.2 万小时|重建式自监督能否保留微小音高变化|
|5|[fpasst_strong_1.pt](https://github.com/fschmid56/PretrainedSED/releases/tag/v0.0.1)|2024-09|约 90M，ImageNet 初始化，帧级 PaSST 和强标蒸馏|密集交替短音和起点位置|
|6|[M2D_strong_1.pt](https://github.com/fschmid56/PretrainedSED/releases/tag/v0.0.1)|2024-09|约 90M，双网络掩码表征预测，再做弱标和强标蒸馏|004/005 持续蜂鸣和金属铃音色|
|7|[ltuncay/BEST-RQ-2.2-base-2M](https://huggingface.co/ltuncay/BEST-RQ-2.2-base-2M)|2026-10|85.7M，层级 MLP 与 Transformer，冻结码本目标|长训练新权重是否带来环境音迁移收益|
|8|[facebook/pe-a-frame-small](https://huggingface.co/facebook/pe-a-frame-small)|2025-10|整包约 440M，DAC 前端与音文塔，帧级对比训练|重模型的时间定位是否转化为音频间拒识|
|9|[mispeech/ced-mini](https://huggingface.co/mispeech/ced-mini)|2023-11|约 9.7M，小型频谱 ViT，弱标集成蒸馏|端侧音色对照，检验弱标短板|
|10|[ASIT_strong_1.pt](https://github.com/fschmid56/PretrainedSED/releases/tag/v0.0.1)|2024-09|约 90M，局部与全局自监督，再做弱标和强标蒸馏|008～010 双击金属音中的独立收益|

第 1、2、3、5、6、10 款都用过约 200 万条 AudioSet 弱标与实取 100,911 段强标训练数据，标注层级有交集，不能直接相加。它们的训练和输入配置见 [PretrainedSED 仓库](https://github.com/fschmid56/PretrainedSED)与 [EfficientSED 仓库](https://github.com/theMoro/EfficientSED)，上表中第 4 款的具体依据为 [Dasheng 官方训练数据说明](https://github.com/XiaoMi/dasheng)。每个检查点的独立规模见交互表“训练方法与规模”。

## 三　公开能力能说明什么

下表的分数均取自 [Schmid 等人论文，表 I、II](https://arxiv.org/pdf/2409.09546)及其[官方结果表](https://github.com/fschmid56/PretrainedSED#student-model-performances-on-audioset-strong-from-paper)。AS 为 AudioSet Strong，DESED 为家庭声音事件检测，DC16 为 DCASE 2016 Task 2 办公声起音检测，容差 50 ms。沿用文献的 0～100 刻度。每列内部越高越好。冻结指固定主干并训练了线性头，与完全免训练的注册匹配有区别。

|架构|AS PSDS1|DESED 冻结|DESED 全调|DC16 冻结 F1|DC16 全调 F1|
|---|---:|---:|---:|---:|---:|
|ATST-F|45.8|47.7|48.2|**77.3**|**92.9**|
|BEATs|**46.5**|48.1|**49.2**|58.3|84.7|
|fPaSST|45.4|45.4|48.2|72.0|88.8|
|M2D|46.3|**49.2**|48.7|70.1|84.8|
|ASiT|46.2|48.1|47.6|62.9|84.1|

ATST-F 在严格起音定位上的优势与当前的鸣响节奏区分关联更直接。BEATs 和 M2D 分别给出全量微调和冻结迁移的强参照。M2D、ASiT 的 DESED 全调分数都低于固定主干，这也是先试小投影的理由。上述结果是论文配置级数据，不能当成所选单次权重在 household10-v2 上的分数。

- [EfficientSED 的进阶版](https://arxiv.org/pdf/2503.11373#page=4)在相近的 AS 强标协议下为 45.25，常规版为 43.86。选择前者。只有约 5M 参数不代表已经具备流式低延迟，仍需实测真实手机的功耗、峰值内存和每次滑窗延时。
- [Dasheng-Base](https://github.com/XiaoMi/dasheng#k-nearest-neighbor-results) 在免参数训练的 KNN 分类中，ESC-50 为 61.9%，US8K 为 73.87%。[CED-Mini](https://github.com/RicherMans/CED) 在 AS-2M 的分类 mAP 为 49.0。二者用途各异，不能把这些数字和上表 PSDS1 放在一起比较。
- [BEST-RQ-2.2 2M 模型卡](https://huggingface.co/ltuncay/BEST-RQ-2.2-base-2M) 报告 X-ARES 环境音均分 61.80，重叠窗口模式为 65.90。2M 指 200 万优化步，未单列实际样本总数。此版本晚于[家族论文](https://www.isca-archive.org/interspeech_2026/tuncay26_interspeech.pdf)，主要依据作者的发布记录。
- [PE-AV 论文](https://arxiv.org/html/2512.19687v1)给出约 9,200 万条多模态底座预训练数据，和帧级对齐阶段的样本数应分开。Small 的模型卡约 450M，HF 张量约 440M，包含文本模块。[DCASE 2026 研究表 2](https://dcase.community/documents/workshop2026/proceedings/DCASE2026Workshop_Saijo_7.pdf#page=4)中，混合声分类准确率 Small 为 75.27%，同组 BEATs 为 76.32%，因此暂时只作为重模型参照。

## 四　黄区执行顺序

1. 用 checkpoints.json 固定确切版本、配置、论文和权重地址。GitHub 主干按 release 的确切名称加载。HF 仓库需处理器、配置及必要的模型实现文件，直接下载单个 safetensors 不够。无需下载其预训练集。开发阶段锁定代码版本和依赖，先跑一个 4 秒样本做输出形状检查。
2. 音频使用 16 kHz 单声道原样输入，PE-A-Frame 按[官方配置](https://huggingface.co/facebook/pe-a-frame-small/blob/main/config.json)重采样至 48 kHz。重采样不会恢复原本 8 kHz 以上内容。遵循各自归一化，不能把通用梅尔频谱传给所有主干。对要求 10 秒的模型按官方封装尾部补零，记录有效时间区域。池化剔除输入补齐区域，切勿把一段提示重复播放到 10 秒。补零仍会经过全局注意力，需要记录这一潜在混杂因素。
3. [PretrainedSED 的封装](https://github.com/fschmid56/PretrainedSED/blob/main/models/prediction_wrapper.py)支持无分类头输出。可在权重正确加载后将 head_type 设为 None，或读取分类层前的序列。不要把 447 类或 527 类的概率当作唯一声音身份特征。BEATs 的 496、ASiT 的 497 包含时频 token，M2D 的 62 个时间位置会插值到 250，三者都不能据此宣称原生具有 40 ms 分辨率。ATST-F 和 fPaSST 的输出直接为 250 × 768 / 10 s。
4. [EfficientSED 入口](https://github.com/theMoro/EfficientSED/blob/main/inference.py)指定 `--model_name fmn10 --seq_model_type tf --seq_model_dim 256 --pretrained advanced-kd-weak-strong`，保留序列层。[Dasheng](https://huggingface.co/mispeech/dasheng-base)取 hidden_states。[BEST-RQ](https://huggingface.co/ltuncay/BEST-RQ-2.2-base-2M)取 last_hidden_state。[PE-A](https://huggingface.co/facebook/pe-a-frame-small)取 audio_embeds，选 small，排除标签提示。[CED](https://huggingface.co/mispeech/ced-mini/blob/main/modeling_ced.py)取 encoder 输出并恢复时间频率网格后再合并频带。
5. 每款各缓存一次特征。5-shot 的 733 次真实判断只用 50 份注册与 92 份不同查询，共 142 份。1/3-shot 可复用相应子集。90 份诊断 WAV 只做额外观察。缓存键至少包含音频哈希、模型版本、读出层和预处理设置。模型输入端只见当前 K 份注册和待测音频，不能借助其他目标模板、路径、分组、批量分数或文件名。
6. 固定两种匹配。第一种对有效帧均值后 L2 归一化，K 个注册向量平均后再次归一化，与查询计算余弦相似度。第二种对每帧归一化，以 1 减余弦为代价，对每条注册和查询做保序的受限动态时间规整（DTW），按路径长度归一化后取 K 份平均相似度。首轮建议统一 ±120 ms 的带宽，换成各模型的帧数并记录实际容差，使用固定首尾和有限的局部拉伸。DTW 可能抵消真正的节奏差异，故保留两种读出作对照。仅用开发数据决定默认读出，不凭测试结果挑每个目标的最优方案。
7. 先做独立开发对照。训练表实际有 3,635 条、215 个 SID，其中 99 个 SID 至少有两条，84 个至少六条。条数不能保证录制独立。已有 485 对正例、159 对指定难负例，可小规模先训投影。单样本 SID 不构造伪独立正对，不把不同 SID 全部当确定负例。对疑似同音异 ID 按来源和音型回避强制拉开。
8. 现成 5-shot 验证只有 4 个目标、28 个正查询和 9 个指定难负例，其中一目标只含一个正查询。优先按训练 SID 与来源分组做独立开发折，保证同一已知回放和所有衍生不跨折，能独立分组才出任务。开发折内训练需要避开留出的身份。锁定全局共享阈值及各 K 的读出后再评测。开发数据不足时以正负排序为主，不宣称稳定的低误报工作点。
9. 晋级建议以相近召回下的 hard、near 两组误收共同决定。两组取目标等权平均，分别报告。无阈值时先看 pos_over_hard 与 pos_over_near，列出每个目标的误收文件。若某款对大多数目标的两项指标均未带来优势，且没有明显计算或内存优势，则停止。先冻结小投影或监督式对比学习，再试末层解冻。保留一款大型模型和一款轻量模型，首批结果不明确再补测后六款。追加针对本次误报的调优后，测试集应视作开发集，另留实机盲测。

## 五　验收表与边界

真实任务按同一 K 下的 pairs.csv 评分。正例 50、原近似音 50、新增近似音 40、其余音型 400、原厨房 100、额外微波炉 93。微波炉视图共 100，和指定近似音重合 7 对。每个目标的总数为 70、71 或 74。上报召回与各组误接收率，同时写清命中数、分母与按目标宏平均。两组近似音每个目标分别只有 5、4 条。看似很小的排名差距，可能仅来自一条录音。多个判断共享源文件，不能当 733 次相互独立的录音。

诊断另表只研究 20 个父查询。对原序和变换分别计算分数，观察原声减原序、原序减变换。15 条乱序中 E19 听感存在争议，单列。20 条遮挡不判负。次数和间隔各 5 条，仅在明确的完整模式语义下解释。不要把诊断拒识率加入模型主排名。

黄区可直接使用随测试集生成的 score_pairs.py。每个模型、特征读出和 K 分开保存 target、query_id、score 三列，越大越匹配。真实表每个键恰好一次。诊断表每个目标配对应的 edit_key 与 sham_key。

~~~sh
python score_pairs.py real_scores.csv --out real_ranking.csv --diagnostic diagnostic_scores.csv --detail diagnostic_comparison.csv
~~~

**暂缓路线**　[OpenBEATs-Large](https://arxiv.org/pdf/2507.14129#page=3) 的 300M 参数和 2 万小时训练有研究价值，但已有同路线强标 BEATs，且其公开训练混合包含 Freesound，本测试有 4 条 FSD50K，尚不能排除来源交叉，未确认有任何实际重合。其他模型同样无法排除预训练见过公开素材。[USAD2-Base](https://huggingface.co/MIT-SLS/USAD2-Base) 有 50 Hz 帧输出，模型卡标为 CC BY-NC-SA 4.0，暂不列入面向产品的首批。通用 CLAP 全局向量、语音专用模型和仅有闭集标签输出的接口，优先级低于可直接读出时间序列的音频模型。

**数据口径**　本地读取 v1.2 的 06_splits/train、validation 和 test_v2 中的冻结 CSV / JSONL。本文没有改变任何划分。家庭声音注册的外推仍受 10 个目标、正例条件相近和独立实机触发信息缺失限制，不能据此推算手机全天误报次数。
