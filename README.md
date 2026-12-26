# JointBERT-CRF：基于 CrossWOZ 的对话行为识别与槽位填充联合模型

本项目在中文跨领域任务型对话数据集 **CrossWOZ** 上实现并训练了 **JointBERT-CRF** 多任务联合模型，对用户侧（`usr`）发言同时完成两项任务：

1. **对话行为识别（Intent / Dialog Act 多标签分类）**：输出 **127** 个对话行为标签的激活概率，如 `Inform+餐馆+推荐菜`、`Request+酒店+电话`、`General+thank+none`；
2. **槽位填充（Slot Filling 序列标注）**：在 **53** 类可抽取槽位上生成 **107** 个 BIO 标签（`O` + `53 × B/I`）的序列，并通过 **CRF（条件随机场）** 建模标签之间的转移约束，用维特比算法解码最优路径。

> **关于仓库文件体积说明**：GitHub 仓库已包含全部代码、实验报告与图表、预处理后的标注数据（`data/processed/`）以及 CrossWOZ 数据库（`data/raw/database/`）。受 GitHub 单文件 100MB 限制，以下大文件未入库：模型权重 `checkpoints/*.pt` 与 `models/`（可用 `train.py` 训练生成，或下载 `bert-base-chinese` 放到 `models/bert-base-chinese`）、CrossWOZ 原始 `data/raw/train.json` 等大文件（不影响推理、Web 查询、评估和测试，`preprocessing` 重跑原始解析时才需要）。

## 1. 模型结构

![模型结构图](results/model_architecture.png)

- **S05 共享编码器**：`bert-base-chinese`（12 层 Transformer，隐藏维度 768），权重已下载至 `models/bert-base-chinese`；
- **S06 对话行为头**：取 `[CLS]` 向量 `h_CLS (B, 768)` → Dropout + Linear → logits `(B, 127)` → `BCEWithLogitsLoss` 训练，推理时 `Sigmoid(probs) >= threshold` 判定激活；
- **S07 槽位头 + CRF**：全部子词向量 `h_all (B, T, 768)` → Dropout + Linear → 发射分数 `(B, T, 107)` → CRF 前向算法计算序列似然、Viterbi 解码最优 BIO 路径；
- **联合损失**：`L = w_da · BCE + w_slot · CRF_NLL`，其中 `CRF_NLL` 按 batch 内有效 token 数平均，使两项损失量级可比（默认 `w_da = w_slot = 1.0`）；
- **S04 标签对齐**：`[CLS]`、`[SEP]` 等特殊符号槽位标签设为 `O(0)`，批内动态补齐位置设为 `-100`（仅对有效位置计算 CRF 似然）；同一英文子词序列被拆成多个子词时，后续子词的 `B-` 自动转为 `I-`。

## 2. 目录结构

```text
JointBERT-CRF/
├── data/
│   ├── raw/                       # CrossWOZ 原始 train/val/test.json、词表、数据库
│   └── processed/                 # ontology.json、bio_usr_{train,val,test}.json、preprocessing_stats.json
├── preprocessing/
│   ├── load_data.py               # S01 原始数据解析与官方数量验收（load_dataset / load_all）
│   ├── ontology.py                # S02 Domain/Intent/DA/BIO 标签体系构建
│   ├── annotation.py              # S03 槽位值分层定位 + 字符级 BIO 转换 + DA 标签提取
│   ├── S02.md                     # S02 标签体系设计说明
│   └── data_preview.md            # 数据统计与真实标注样例预览
├── src/
│   ├── labels.py                  # 127 DA / 107 BIO 标签映射 LabelVocab
│   ├── dataset.py                 # S04 子词对齐、多热编码、动态补齐 Dataset/Collator
│   ├── crf.py                     # 纯 PyTorch CRF 层（前向算法 + 向量化 Viterbi，零额外依赖）
│   ├── model.py                   # S05–S07 JointBERT-CRF 模型与联合损失
│   ├── evaluation.py              # 统一评估口径、字符跨度还原、阈值调优、分领域指标
│   └── metrics.py                 # 多标签 micro/macro F1 与严格实体级 BIO P/R/F1
├── train.py                       # 训练入口（bf16 AMP、差分学习率、最优模型保存、阈值调优）
├── evaluate.py                    # 验证/测试评估入口（指标 JSON、预测明细、图表、Markdown 报告）
├── predict.py                     # 单句 / 批量 / 交互式推理 Demo
├── run_all.py                     # 一键复现：预处理 → 训练 → 评估 → 推理与报告（可加 --with_ablation）
├── scripts/                       # 结构图绘制、OOD 测试、实验报告自动生成脚本
├── tests/                         # pytest 单元测试（CRF 暴力核对、Web 查询逻辑等）
├── webapp/                        # Web 聊天封装：后端 NLU 查询服务 + Starlette API + 聊天页面
│   ├── nlu_service.py             # 模型推理、数值/设施归一化、上下文继承与 CrossWOZ 数据库检索
│   ├── server.py                  # Starlette + Uvicorn 服务入口（127.0.0.1:8000）
│   └── static/index.html          # 现代化聊天框页面（气泡、结果卡片、模型解析折叠面板）
├── models/bert-base-chinese/      # 本地预训练 BERT 权重
├── checkpoints/                   # best_model.pt、last_model.pt、tokenizer、label_maps.json
├── results/                       # 训练曲线、评估指标、预测明细、误差案例、结构图等实验产物
└── 实验报告.md                     # 完整实验报告（含消融实验与误差分析）
```

## 3. 环境说明

本机已配置可直接运行的虚拟环境：项目根目录 `.venv`（基于 `D:\Anaconda\envs\pytest` 的 `python -m venv --system-site-packages` 创建，并单独安装了缺失的 `fsspec`、`pytest`、`seqeval`、固定 `numpy==1.26.4`）。

- Python：`3.11.14`
- PyTorch：`2.9.1+cu126`（GPU：RTX 4070 Laptop，支持 bf16）
- transformers：`5.27.1`（代码已显式设置 `use_kernels=False`，使用标准 PyTorch 算子，避免拉取远程自定义内核）

> 提示：若直接用系统解释器运行而遇到 `No module named 'fsspec'`，可在命令前加 `PYTHONNOUSERSITE=1`（隔离用户目录中残缺的包），或直接使用 `.venv/Scripts/python.exe`。

在全新机器上重建环境的通用方式：

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -r requirements.txt
```

若模型目录 `models/bert-base-chinese` 不存在，可手动下载，或让 `train.py` 直接传 Hugging Face 模型名 `--model_name_or_path bert-base-chinese`（会自动下载）：

```bash
HF_ENDPOINT=https://hf-mirror.com .venv/Scripts/python -c "from huggingface_hub import snapshot_download; snapshot_download('bert-base-chinese', local_dir='models/bert-base-chinese', allow_patterns=['config.json','vocab.txt','tokenizer.json','model.safetensors'])"
```

## 4. 快速上手

Windows 下建议先执行 `set PYTHONNOUSERSITE=1`（Linux/macOS 为 `export PYTHONNOUSERSITE=1`），以下命令默认在项目根目录执行、解释器为 `.venv/Scripts/python`：

### 4.1 一键复现全流程

```bash
.venv/Scripts/python run_all.py --skip_train   # 跳过训练，直接评估 + 推理 + 生成实验报告
.venv/Scripts/python run_all.py                # 完整重训 + 评估 + 报告（加 --with_ablation 连同消融一起跑）
```

### 4.2 分步运行

```bash
# 1) S01–S03 数据预处理与标签体系构建
.venv/Scripts/python -m preprocessing.ontology
.venv/Scripts/python -m preprocessing.annotation

# 2) 训练（默认 4 epochs, batch_size=64, bf16）
.venv/Scripts/python train.py

# 3) 评估（同时跑 val 和 test，生成 results/metrics_report.md 等文件）
.venv/Scripts/python evaluate.py --split all

# 4) 推理示例（不带 --text 时运行内置 4 条示例）
.venv/Scripts/python predict.py --text "帮我找一家有室内游泳池、价格在300元以下的酒店" --text "门票50元以内的景点有哪些"
.venv/Scripts/python predict.py --interactive

# 5) 消融实验：槽位头去掉 CRF（退化为逐 token Softmax）
.venv/Scripts/python train.py --no_crf --epochs 4 --output_dir checkpoints_softmax --results_dir results_softmax
.venv/Scripts/python evaluate.py --checkpoint checkpoints_softmax/best_model.pt --split test --results_dir results_softmax

# 6) 单元测试
.venv/Scripts/python -m pytest tests -q
```

### 4.3 Web 聊天界面与下游查询封装（对接 CrossWOZ 数据库）

项目内置了一个类 ChatGPT 风格的聊天网页 + 后端封装（`webapp/`，基于 Starlette + Uvicorn，无需 Node 构建）：

```bash
# 启动服务（模型在启动时预热加载到 GPU，约 3 秒）
.venv/Scripts/python -m webapp.server --host 127.0.0.1 --port 8000
```

浏览器打开 **`http://127.0.0.1:8000`** 即可直接对话：

- **完整链路**：输入一句话 → 后端 `JointBertCRF` 模型做 127 维意图多标签分类 + CRF 107 维槽位序列标注 → 提取价格/评分区间与设施/菜品/名称约束 → 查询 `data/raw/database/` 下的餐馆、酒店、景点、地铁数据库 → 返回自然语言回复与商家结果卡片。
- **前端展示**：聊天气泡、检索条件胶囊、结果卡片网格（评分、价格、地址、电话、推荐菜/设施标签），每条回复底部可展开 **「查看模型解析」**，查看模型原始预测的意图概率与 CRF 槽位值。
- **多轮上下文**：支持会话级指代与省略追问（例如先问“颐和园门票多少钱”，再问“它电话多少”“周边有什么酒店”），右上角「新对话」可清空上下文；数值无完全匹配结果时会保留设施/菜品等核心条件自动放宽价格或评分并明确提示。
- **HTTP API**（方便接入其他前端/程序）：
  - `GET /api/health`：模型与设备状态（`cuda`、标签维度 127/107 等）
  - `POST /api/chat`，JSON 请求体 `{"session_id": "u1", "message": "颐和园门票多少钱"}` → 返回 `reply`、`intents`、`crf_slots`、`filters`、`cards`、`total_hits`、`nlu_ms` 等
  - `POST /api/reset`，JSON `{"session_id": "u1"}`：清空指定会话上下文
- **URL 演示参数**：`/?demo=<句子1>&demo=<句子2>&expand=1` 可自动串行发送演示问题并展开模型解析面板（便于截图与演示）。

## 5. 实验结果摘要

> 以下为实测结果（完整分析见 [实验报告.md](实验报告.md) 与 [results/metrics_report.md](results/metrics_report.md)，训练随机种子 `42`）。

最佳模型为第 **4** 轮（训练总耗时约 11.5 分钟），验证集调优后的意图 Sigmoid 阈值为 **0.45**。在独立的 **test** 集（4,238 条用户发言）上的实测结果：

| 任务 | 指标 | 验证集 (val) | 测试集 (test) |
| --- | --- | ---: | ---: |
| 对话行为（多标签） | micro Precision / Recall / F1 | 0.9513 / 0.9555 / **0.9534** | 0.9519 / 0.9534 / **0.9526** |
| 对话行为（多标签） | macro F1 / 完全匹配率 DA-EM | 0.6771 / 0.8610 | 0.6560 / 0.8572 |
| 槽位填充（CRF 序列标注） | 实体级 Precision / Recall / F1 | 0.9760 / 0.9880 / **0.9820** | 0.9751 / 0.9862 / **0.9806** |
| 槽位填充（CRF 序列标注） | 句级完全匹配率 Slot-EM | 0.9759 | 0.9738 |
| 联合任务 | 两任务同时完全正确率 Joint-EM | 0.8534 | **0.8492** |

### CRF 消融对比（测试集，完全相同的超参数与 4 轮训练）

保持 BERT、学习率、损失权重、随机种子与训练轮数一致，仅将槽位头从 CRF 换成逐位置 Softmax：

| 测试集指标 | JointBERT-CRF | JointBERT-Softmax（无 CRF） | CRF 带来的差值 |
| --- | ---: | ---: | ---: |
| DA micro-F1 | 0.9526 | 0.9516 | +0.0011 |
| Slot 实体 F1 | **0.9806** | 0.9786 | **+0.0020** |
| Slot 句级完全匹配率 | 0.9738 | 0.9719 | +0.0019 |
| Joint-EM | **0.8492** | 0.8447 | **+0.0045** |

### 产物索引

- 模型权重：`checkpoints/best_model.pt`（最佳模型，含标签词表与阈值）、`checkpoints/last_model.pt`；消融模型位于 `checkpoints_softmax/`
- 曲线与对比图：`results/training_curves.png`、`results/metrics_summary.png`、`results/ablation_comparison.png`、`results/model_architecture.png`
- 详细指标与报告：`results/test_metrics.json`、`results/metrics_report.md`（含真实误差案例）、`results/predict_demo.json`、`results/ood_demo.json`
- 单元测试：`pytest tests -q` 共 11 项测试全部通过（含 CRF 暴力枚举核对、向量化补齐解码核对、官方 142→127 词表一致性核对、seqeval 指标交叉验证、模型反向传播与存取一致性）。

## 6. 参考资料

- Zhu et al. *CrossWOZ: A Large-Scale Chinese Cross-Domain Task-Oriented Dialogue Dataset*. TACL, 2020.
- Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL, 2019.
- Chen et al. *Joint BERT Model for Intent Detection and Slot Filling*. 2019.
- Lafferty, McCallum, Pereira. *Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data*. ICML, 2001.
