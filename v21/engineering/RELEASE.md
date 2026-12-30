# 家电提示音数据集 V2.1

只限已授权的项目内部环境。原始录音可能含有人声等家庭背景。请勿外传、上传或转授权。发布包内没有模型、梯度或微调结果。

## 训练入口

从 [train_full/train.csv](train_full/train.csv) 读取 2,846 个全长事件。每行对应一个原始 WAV 和一个完整事件 WAV，合计约 3.07 小时的事件音频。切片按原有 v1.2 事件边界保留。raw_path 指向未改动的母录音，包含前后背景及原始声道，合计约 4.82 小时。两者属于同一条录音，勿重复计数。路径均相对于 train_full。默认读取 path 对应的 16 kHz 单声道事件。原始 WAV 与事件 WAV 均按字节复制。

|分组|条数|标签含义|
|---|---:|---|
|core_pairs|117|V2.0 原声全长核心，含 15 条 A 和 102 条经复核的 C。沿用 [限定配对](train_full/core_relations.csv)，仅 allowed=1 的关系可用|
|direct_candidate|247|新增历史 A 级直接审核候选，沿用旧 SID 及风险标记|
|propagated_candidate|2,181|新增历史 B 级弱监督候选，标签来自训练侧 A 级参考|
|review_required|301|27 条 A 和 274 条 B。保留音频和历史标签，存在直接争议、原有审核异议、源标签别名、采样点相同但 SID 冲突，或依赖上述参考。默认排除其身份监督，可用于不依赖标签的研究|

合计 289 条 A、2,455 条 B、102 条 C，152 个历史 SID。A 只表示有直接审核记录。各级均未取得人工金标。sound_id 是历史身份候选。禁止从 SID 不等直接推断两段录音应该互相拒识。v2_cue 只用于还原旧的配对规则。2,455 条 [B 到 A 的标签依赖](train_full/label_links.csv) 与已复核的正对分开提供，不能当作新增的独立监督。warnings 是以往流程的谨慎筛选信号。review_reason 是本版身份复核原因。[复核队列](train_full/label_review.csv)是训练清单的子集。

放宽的是训练内部共享来源、同一参考、同批次及相关录音的限制。保留 [177 对已知局部重复](train_full/shared_segments.csv)，其中 4 对的历史 SID 不同，涉及的 6 个文件全部进入复核队列。1,316 条历史来源风险组关联多个 SID，存在误标或同源多音型的可能。batch、component 和 source_risk 可做分组采样或平衡，不保证是独立物理触发。按音频条数直接抽样会过度强调高频 SID，最大一个有 666 条。不要把文件名、设备名、分组或标签元数据作为模型输入。

## 读取示例

使用 Python 3.11 以上和 NumPy。在 train_full 目录运行以下 Python 代码。

```python
from loader import Corpus
data = Corpus()
x, valid, intervals = data.read("U053570")
assert len(x) == 83840
batch, mask, intervals = data.batch(["U053530", "U053570"])
reviewed = data.core_relations()
weak = data.propagation(include_flagged=True)
```

* 默认 full 返回未补零的 float32 全长事件波形、有效采样掩码、事件区间。batch 只在右侧补齐到本批最长项。True 代表真实采样点。
* [events.csv](train_full/events.csv) 对应 2,930 个标注区间。所有索引都是 16 kHz 采样点，含左不含右。raw_start、raw_stop 相对原始母录音，clip_start、clip_stop 相对事件音频。train.csv 的 start_in_raw、stop_in_raw 为事件文件在母录音中的边界。
* 可选 center4 只允许完整覆盖原标注的居中窗口，共 1,825 条。event4 根据标注调整切点，可覆盖 1,878 条，仅用于训练。另有 968 条标注跨度超过四秒，保持 full。裁剪不完整会直接报错。事件位置属于离线标签，测试或手机推理时不能依赖真实位置。
* propagation() 默认返回 96 条没有旧警告的历史依赖。显式 include_flagged=True 还包括 2,085 条带警告的弱监督候选。两种均排除待复核标签。全量音频均可通过 ids 及 read 读取，未赋予所有历史 SID 统一的强监督权重。
* 统计见 [summary.json](train_full/summary.json) 和 [sid_counts.csv](train_full/sid_counts.csv)。shot_capacity 仅以 K+1 个文件或推定批次为门槛，不保证每对标签可靠或满足独立评测。

## 评测保持 V2.0 不变

[验证索引](indices/validation.csv) 汇集原 calibration 23 条、development 10 条，两者的原用途和任务保持不变。[内部评测索引](indices/test.csv) 包含 real_eval 101 条，其中 23 条项目内提示音，另有 18 条其他干扰和 60 条压力测试输入。[其他诊断](indices/diagnostics.csv) 共 1,548 条。以上三个索引是在 1,682 个评测包输入上建立的查阅视图。kit_path 相对 eval_offline。原始模板和查询应使用 [冻结评测包](eval_offline/README.md) 中的任务表。所有评测输入均已曝光，不是从未使用过的盲测。

评测包中的 fit_scope.csv 与 v2_whitelist 限定 V2.0 历史训练来源。V2.1 扩展训练后不能声明为旧白名单或冻结原始模型。本版未修改评测程序，也未引入新分数。历史 v1.2 或 rc2 的训练、验证用途已有调整，不得混用旧分区。当前核查只覆盖训练与 V2.0 评测之间的已知依赖，不保证缺少会话记录的物理录音互相独立。

## 完整性验证

在本目录运行以下命令。无需联网或访问旧项目。请勿使用 Python 优化模式。

```powershell
python -B verify_release.py
python -B eval_offline/evaluate.py verify
```

[FILES.csv](FILES.csv) 覆盖除它自身与 Python 运行缓存之外的全部交付文件。请将自己的实验输出和缓存放在包外。
