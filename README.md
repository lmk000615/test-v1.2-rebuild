# 家电提示音 test v1.2 · 黄区离线重建

[AI 交接与验收](AGENTS.md) · [重建脚本](rebuild.py) · [冻结清单](snapshot.zip)

从黄区本地文件恢复录音、切片、标签、声音身份、训练采样表、验证任务和试听页。独立测试集仍在建设。仓库不含录音、原配 TXT、模型、特征缓存或训练结果。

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

