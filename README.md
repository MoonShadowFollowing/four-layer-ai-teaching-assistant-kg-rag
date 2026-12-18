# 人工智能课程项目 · 第五阶段：跨语言 RAG 教学助理

一个**完全本地运行、默认不联网、主流程只用 Python 标准库**的教学助理原型。它把课程里拆开做的四层东西装进同一个系统：课堂规则与概率推理（决策层）、知识图谱上的多跳搜索（搜索层）、小样本视觉学习（表征层）、跨语言检索与逐句事实校验（生成校验层），并用五个网页视图把每一层的结果直接摆出来。

- 启动后访问 <http://127.0.0.1:8766>，五个视图共用同一套 JSON 接口。
- 除小样本真实训练（`fewshot/`，需要 PyTorch）外，其余功能只需 Python 3.10+，不需要 `pip install`、GPU、数据集或网络。
- 所有实验数字都由仓库里的脚本重新生成；网页只读结果文件，不在浏览器里重算。

![四层教学助理：五个视图与对应模块](docs/figures/architecture.svg)

## 目录

- [系统架构](#系统架构)
- [五个视图](#五个视图)
- [快速开始](#快速开始)
- [目录结构](#目录结构)
- [复现实验](#复现实验)
- [实验结果](#实验结果)
- [报告提到 vs 系统实现](#报告提到-vs-系统实现)
- [数据与诚信边界](#数据与诚信边界)
- [提交到 GitHub](#提交到-github)
- [许可与复用](#许可与复用)

## 系统架构

| 层 | 负责什么 | 关键文件 | 主要产物 |
|---|---|---|---|
| 决策层 | 41 条专家规则 + 贝叶斯网络 + Mamdani 模糊推理 + 融合门控；条件索引把平均检查次数从 41.00 降到 5.98 | `legacy/hybrid_reasoner.py`、`decision/experiment.py` | `results/experiment_summary.json`、`results/*.csv`、`results/model_accuracy.svg` |
| 搜索层 | 图上多跳问答：BFS、手工 A\*、GA A\*、GA A\*+学习评估、混合架构、MCTS；含搜索树逐步回放与失败案例 | `search/run.py`、`integration.py` | `results/metrics.json`、`results/per_question.json`、`results/failures.json`、`results/search_expansions.svg` |
| 表征层 | ResNet12 / MAML / 特征校准 + 原型更新；免训练的二维机制模拟另做一页 | `fewshot/experiment.py`、`fewshot/real_upgrade.py`、`web/fewshot-sim.html` | `fewshot/真实实验汇总.json`、`results/fewshot_accuracy.svg` |
| 生成校验层 | 32 维共享编码检索 + 候选重排 + 逐句事实校验（数字 / 否定 / 未登录词 / 跨文档错配），可接本机 Ollama | `crossrag/engine.py`、`crossrag/train.py`、`crossrag/evaluate.py`、`crossrag/stress.py` | `crossrag/results.json`、`crossrag/stress.json`、`crossrag/ollama_results.json` |

服务端是 `app.py` 里一个 `ThreadingHTTPServer`：只暴露白名单静态文件、只读 JSON 接口和三个 POST 查询接口（`/api/infer`、`/api/search`、`/api/crossrag/query`），带来源校验与请求体大小限制，默认端口 8766。

## 五个视图

| 视图 | 地址 | 内容 | 数据来源 |
|---|---|---|---|
| ① 学习风险评估与补学路径 | `/#learner` | 输入成绩、出勤、作业、学习时间、先修比例；四路推理给出风险等级、依赖路径与完整补学清单 | `POST /api/infer` |
| ② 多跳图谱问答 + 搜索树回放 | `/#search` | 选题目与算法（BFS / 手工 A\* / GA A\* / GA A\*+学习 / 混合 / MCTS），逐步回放扩展轨迹 | `POST /api/search` |
| ③ 搜索预算压力与失败案例复现 | `/#experiments` | 决策层 8 列表格 + 条件索引（表 3-2）+ 六算法预算 160 / 压力 8 对比（表 4-1）+ 失败案例 | `GET /api/decision`、`GET /api/experiments` |
| ④ 小样本二维机制模拟 | `/#fewshot` | 免训练合成特征演示 1-shot / 5-shot、统计校准、原型更新；另附真实 mini-ImageNet 初步实验页 | `web/fewshot-sim.html`、`web/fewshot-real.html` |
| ⑤ 跨语言检索 + 生成 + 逐句校验 | `/#crossrag` | 斯瓦希里语提问 → 证据检索 → 生成/摘录 → 逐句风险报告 → 拦截与回退；含检索对比、整段 vs 逐句、Ollama 四组消融 | `POST /api/crossrag/query`、`GET /api/crossrag/*` |

视图五也可以单独打开：<http://127.0.0.1:8766/crossrag.html>。所有视图都指向同一个正在运行的服务，刷新页面不会丢实验数据。

## 快速开始

```bash
# 1. 取得代码（克隆或直接解压）
git clone <你的仓库地址> crosslingual-rag-teaching-assistant
cd crosslingual-rag-teaching-assistant

# 2. 启动（Python 3.10+，无需安装第三方包）
python app.py                 # 自动打开浏览器；--no-browser 只启动服务
python app.py --port 8767     # 8766 被占用时换端口
```

Windows 用户也可以双击 `scripts/启动系统.bat`（等价于在项目根目录运行 `python app.py`）。服务启动后终端会打印实际地址；按 `Ctrl+C` 停止。

**可选：接本机 Ollama。** 先安装并启动 Ollama、`ollama pull deepseek-r1:7b`，然后在启动服务**之前**设置环境变量：

```powershell
$env:RAG_OLLAMA_MODEL = "deepseek-r1:7b"
python app.py
```

不设置该变量时，视图五只使用本地编码器 + 英文原文摘录，不会发起任何模型调用。

**可选：让搜索层调用外部 LLM 判断节点价值。** 需要同时设置 `LLM_BASE_URL`、`LLM_MODEL`、`LLM_API_KEY`，并在请求里传 `"use_llm": true`；未配置时接口返回 400 并说明缺哪个变量，不会静默失败。网页默认不勾选，也不会自动调用。

## 目录结构

```
.
├─ app.py                    本机 HTTP 服务（静态白名单 + JSON 接口）
├─ integration.py            风险推理 ↔ 图谱搜索的整合入口，生成 docs/实验报告.md 与 results/
├─ test_integration.py       5 项集成测试（含 HTTP 冒烟）
├─ demo5.py                  命令行版第五阶段演示
├─ web/                      前端（纯静态，无构建步骤）
│  ├─ index.html             五视图外壳
│  ├─ integrated.js          视图切换、表单、渲染
│  ├─ style.css
│  ├─ crossrag.html          视图五独立页面
│  ├─ fewshot-sim.html       视图四：免训练机制模拟
│  └─ fewshot-real.html      视图四：真实 mini-ImageNet 初步实验
├─ decision/                 决策层：41 条规则 + 贝叶斯 + 模糊 + 条件索引实验
│  ├─ experiment.py          复现表 3-1 / 表 3-2
│  └─ data/students.csv      600 条固定种子模拟记录
├─ search/                   搜索层：六种算法 + 自测
│  ├─ run.py
│  └─ test_search.py
├─ legacy/                   上一版风险推理引擎与 10 节点知识库（逐字保留）
│  ├─ hybrid_reasoner.py
│  ├─ knowledge.json
│  └─ test_system.py
├─ fewshot/                  表征层：ResNet12 / MAML / 校准 + 原型更新
│  ├─ experiment.py          免训练二维机制模拟
│  ├─ real_upgrade.py        真实 mini-ImageNet 训练脚本（需 PyTorch）
│  ├─ prepare_data.py        数据准备（需自备 mini-ImageNet）
│  ├─ 真实实验汇总.json      14 组 1/5-shot 结果 + 局限说明
│  └─ README.md              方法、预算与结论边界
├─ crossrag/                 生成校验层：跨语言检索 + 逐句校验
│  ├─ engine.py              编码器、检索、生成、check()/review_sentences()
│  ├─ train.py               从零训练 32 维共享编码（纯标准库）
│  ├─ evaluate.py            表 6-4 检索三法对比
│  ├─ stress.py              整段 vs 逐句的 60 条受控回归
│  ├─ eval_ollama.py         本机 Ollama 四组消融（无模型则跳过）
│  ├─ corpus.json            12 篇可信文档 + 12 篇干扰文档
│  └─ encoder.json           已训练编码器权重（可直接推理）
├─ results/                  决策层与搜索层结果、CSV 与 4 张 SVG
├─ docs/
│  ├─ 使用说明.md            详细操作、演示脚本与常见问题
│  ├─ 实验报告.md            由 integration.py 自动生成
│  ├─ figures/architecture.svg
│  ├─ 历史说明/              前几阶段的说明笔记（保留原样）
│  └─ archive/               已被取代的旧页面
├─ scripts/
│  ├─ figures.py             由结果 JSON 生成图表
│  ├─ architecture.py        生成架构图
│  ├─ check_all.py           一次跑完所有不依赖 torch 的检查
│  ├─ smoke_http.py          真起服务逐条打接口的冒烟检查
│  └─ *.bat                  Windows 启动/复现入口
├─ .github/workflows/ci.yml  推送即跑的冒烟检查
├─ requirements.txt          主流程无第三方依赖（文件里只有说明）
└─ requirements-train.txt    仅真实小样本训练需要
```

`app.py`、`integration.py`、`crossrag/*.py` 之间是**同级目录导入**（`from engine import ...`），所以这些脚本必须留在仓库根目录；移动它们会破坏导入路径。

## 复现实验

所有命令都在**项目根目录**执行。

| 命令 | 作用 | 依赖 | 产物 | 量级 |
|---|---|---|---|---|
| `python app.py` | 启动网页 | 无 | 五个视图 | 秒级启动 |
| `python integration.py` | 重算搜索层六算法、GA 权重、分类器与承接示例 | 无 | `results/*.json`、`docs/实验报告.md` | 十几秒 |
| `python test_integration.py` | 5 项集成测试（含 HTTP 冒烟） | 无 | 终端输出 | < 1 秒 |
| `python decision/experiment.py` | 复现表 3-1 / 表 3-2 | 无 | `results/experiment_summary.json`、3 个 CSV、3 张 SVG | 2 秒左右 |
| `python crossrag/train.py` | 从零训练 32 维共享编码器（320 步，种子 42） | 无 | `crossrag/encoder.json` | 分钟级 |
| `python crossrag/evaluate.py` | 表 6-4 检索三法对比 + 36 条一致性用例 | 无（用已有编码器） | `crossrag/results.json` | 十几秒 |
| `python crossrag/stress.py` | 60 条受控回归：整段 vs 逐句 | 无 | `crossrag/stress.json` | 秒级 |
| `python crossrag/test_crossrag.py` | 校验器与检索单元自测 | 无 | 终端输出 | 秒级 |
| `python crossrag/eval_ollama.py --model deepseek-r1:7b` | 四组 Ollama 消融 | 本机 Ollama + 模型 | `crossrag/ollama_results.json` | 数十分钟（26 题 × 4 组） |
| `python search/test_search.py` | 搜索层自测 | 无 | 终端输出 | 秒级 |
| `python legacy/test_system.py` | 上一版风险引擎自测 | 无 | 终端输出 | 秒级 |
| `python scripts/figures.py` | 由结果 JSON 重画 4 张 SVG | 无 | `results/*.svg` | 秒级 |
| `python scripts/architecture.py` | 重画架构图 | 无 | `docs/figures/architecture.svg` | 秒级 |
| `python scripts/check_all.py` | 串起上面所有不依赖 torch 的检查 | 无 | 汇总输出 | 1 分钟内 |
| `python scripts/smoke_http.py` | 真起服务逐条打接口（含越权路径与超长请求体） | 无 | 终端输出 | 几秒 |
| `python fewshot/real_upgrade.py` | 真实 mini-ImageNet 训练与评测 | PyTorch + GPU + 数据集 | `fewshot/真实实验汇总.json` | 数小时 |

Windows 下也可以双击 `scripts/` 里的批处理：`启动系统.bat`、`复现实验.bat`、`直接演示第五阶段.bat`、`跨语言复现.bat`。

## 实验结果

数字均取自仓库内的结果文件（`results/`、`crossrag/`、`fewshot/`）。**毫秒是机器相关量，跨机器只能比较倍率**，下表给出的是本仓库生成时的读数。

### 表 3-1 决策层（600 条模拟记录，种子 20261026，正类率 21.33%）

| 方法 | 准确率 | 精确率 | 召回率 | F1 | 加噪准确率 | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---|
| 确定性规则 | 0.7267 | 0.4072 | 0.6172 | 0.4907 | 0.7000 | 79 / 357 / 115 / 49 |
| 贝叶斯网络 | 0.7700 | 0.4709 | 0.6328 | 0.5400 | 0.7433 | 81 / 381 / 91 / 47 |
| 模糊推理 | 0.5533 | 0.3056 | 0.8594 | 0.4508 | 0.5267 | 110 / 222 / 250 / 18 |
| 混合推理（门控融合） | 0.7350 | 0.4286 | 0.7266 | 0.5391 | 0.7033 | 93 / 348 / 124 / 35 |

### 表 3-2 条件索引（同一批样本，80 轮）

| 规则匹配方式 | 平均检查次数 | 80 轮总耗时 | 倍率 | 结论签名 |
|---|---:|---:|---:|---|
| 逐条扫描 | 41.00 | 338.7 ms | 1.00× | 完全一致 |
| 条件索引 | 5.98（−85.4%） | 240.7 ms | 1.41× | 完全一致 |

### 表 4-1 搜索层（81 题中测试集 16 题；默认预算 160，压力预算 8）

| 方法 | 准确率 | 平均扩展（预算 160） | 冗余比例 | 压力预算 8 平均扩展 |
|---|---:|---:|---:|---:|
| BFS | 1.000 | 21.19 | 0.0645 | 7.50 |
| 手工 A\* | 1.000 | 5.19（−75.5%） | 0.0000 | 5.19 |
| GA A\* | 1.000 | 4.19（−80.2%） | 0.0000 | 4.19 |
| GA A\* + 学习评估 | 1.000 | 4.63 | 0.0000 | 4.62 |
| 混合架构（专家剪枝） | 1.000 | 4.63 | 0.0000 | 4.62 |
| MCTS | 1.000 | 36.63 | 0.1866 | 7.56 |

### 表 5-1 小样本（真实 mini-ImageNet，300 步预算，每种 shot 50 个 episode）

| 方法 | 1-shot 准确率 | 5-shot 准确率 |
|---|---:|---:|
| 普通 ResNet12 + 线性头 | 22.72% | 25.12% |
| 普通 ResNet12 + 原型 | 22.08% | 25.20% |
| MAML | 20.24% | 20.00% |
| 对齐骨干 + 普通原型 | 25.44% | 27.52% |
| 对齐骨干 + 特征校准 | 25.76% | 27.68% |
| 对齐骨干 + 原型更新 | 25.44% | 27.60% |
| 对齐骨干 + 联合方案 | 25.76% | 26.96% |

5-way 随机基线为 20%，300 步预算下结果接近随机水平，只用于验证工程链路。

### 跨语言检索（26 道测试题：24 可答 + 2 不可答）

| 检索方式 | 答案准确率 | Recall@3 | 证据覆盖率 | 无证据支持占比 |
|---|---:|---:|---:|---:|
| 普通词项 RAG | 0.5000 | 0.5000 | 0.4231 | 0.0000 |
| 双语共享编码（dense） | 0.8846 | 0.9583 | 0.8462 | 0.0455 |
| 编码 + 重排（hybrid） | 0.8846 | 0.9583 | 0.8462 | 0.0455 |

逐句校验一致性用例：35 / 36 = 97.2%。

### 整段 vs 逐句（60 条受控回归，每组 12 条）

| 类型 | 整段检查命中 | 逐句校验命中 |
|---|---:|---:|
| 原文 | 0 / 12 | 0 / 12 |
| 追加错误数字 | 12 / 12 | 12 / 12 |
| 追加否定 | 12 / 12 | 12 / 12 |
| 替换主题 | 12 / 12 | 12 / 12 |
| 跨文档拼接 | 0 / 12 | 12 / 12 |

### 本机 Ollama 四组消融（`deepseek-r1:7b`，26 题）

| 组 | 证据覆盖率 | 可答题支持率 | 不可答拒答率 | 实质风险率 | 平均耗时 |
|---|---:|---:|---:|---:|---:|
| ① 抽取式基线 | 0.8462 | 0.8750 | 1.0000 | 0.0385 | 1.8 ms |
| ② 直接提问（无检索） | 1.0000 | 0.6667 | 0.0000 | 0.3846 | 8773.5 ms |
| ③ 检索 + 生成（无校验） | 0.8846 | 0.6667 | 0.0000 | 0.2692 | 7282.2 ms |
| ④ 检索 + 生成 + 逐句校验 | 0.8462 | 0.8750 | 1.0000 | 0.0385 | 3769.3 ms |

组④的拦截统计：26 题中 22 条放行、14 条被拦截（6 条实质风险 + 8 条仅未登录词）、4 条被检索阈值直接拒答。

图表：`results/model_accuracy.svg`、`results/noise_accuracy.svg`、`results/rule_checks.svg`、`results/search_expansions.svg`、`results/stress_detection.svg`、`results/ollama_ablation.svg`、`results/fewshot_accuracy.svg`。

## 报告提到 vs 系统实现

课程报告里描述而旧版本网页没有实现的部分，这一版都补上了：

| 报告中的说法 | 系统中的位置 |
|---|---|
| 视图三展示决策层四路推理与条件索引（表 3-1 / 表 3-2） | `web/index.html` 的 `#experiments` 首屏面板 + `GET /api/decision` |
| 搜索预算压力对比与失败案例复现 | `GET /api/experiments` 返回 `stress` 与 `failures`，页面可选预算并回放失败题 |
| 视图五的 Ollama 生成与逐句校验报告、拦截回退 | `web/crossrag.html` 第 7 节 + `GET /api/crossrag/ollama`（含拦截统计与消融图） |
| 整段 vs 逐句的 60 条受控回归 | `crossrag/stress.py` + 页面第 6 节 `#stress` |
| 跨文档错配提示（相似度 > 0.65 且高出当前证据 0.12） | `crossrag/engine.py` 的 `review_sentences()` |
| 检索三法对比（词项 / 编码 / 重排） | `GET /api/crossrag/results` + 页面第 5 节 |
| GA 权重与学习评估的消融 | `results/ga_weights.json`、`results/classifier.json`，六算法在表 4-1 内对比 |
| 小样本真实实验与模拟分开 | `web/fewshot-real.html` 与 `web/fewshot-sim.html` 两个独立页面 |
| 报告里的图表 | `scripts/figures.py` 从结果 JSON 直接生成 SVG，不写死数字 |

## 数据与诚信边界

这部分请和数字一起看，否则结论会被读大：

- **数据是课程自建的。** `decision/data/students.csv` 是固定种子生成的 600 条模拟学生记录；斯瓦希里语问题由作者自编，24 篇文档为自写英文材料，**未做母语者复核**，不是 TyDiQA 一类基准；mini-ImageNet 真实实验只有 300 步预算。
- **检索评测是闭集改写划分**，题目由模板与改写生成，训练/验证/测试共享同一批文档，不能宣称开放域泛化。
- **编码器是 32 维共享词向量**（`Embedding(213,32)`，AdamW，320 步，种子 42），不是预训练 Transformer；表 6-4 的数字来自这个小模型。
- **事实校验是相似度 + 数字 / 否定 / 未登录词 / 文档错配的风险筛查**，不是通用自然语言推理；"无证据支持占比"与"实质风险率"都是代理指标，不等于正式幻觉率。
- **60 条压力样例按规则构造**，用于受控回归调试，不能外推到真实模型幻觉率；原报告的 36 条测试另计。
- **Ollama 四组结果由本机 `deepseek-r1:7b` 跑出**，耗时不可跨机比较；仓库不含模型权重，也不含视频与数据集。
- **搜索层只有 10 个课程实体的手绘图**，81 道题由模板组合，属于传导式评测；GA 在验证集上选权重，存在选择偏差；启发函数不保证可采纳，不宣称 A\* 最优性。
- **小样本层没有端侧部署**，也未做多种子统计；300 步预算的结果不能作为收敛结论。
- 生成的回答默认是**证据摘录**，不是大模型生成；只有配置了 `RAG_OLLAMA_MODEL` 才会调用本机模型。

## 仓库

<https://github.com/MoonShadowFollowing/four-layer-ai-teaching-assistant-kg-rag>

```bash
git clone https://github.com/MoonShadowFollowing/four-layer-ai-teaching-assistant-kg-rag.git
cd four-layer-ai-teaching-assistant-kg-rag
python app.py --no-browser          # 打开 http://127.0.0.1:8766/
```

仓库只放代码、数据与实验产物：`.gitignore` 排除了 `__pycache__`、虚拟环境、本地缓存、课程 PPT/讲义/论文正文与压缩包，`requirements.txt` 说明主流程无第三方依赖，CI 在推送时自动跑冒烟检查。

发布前请自行确认两件事：

1. **课程论文正文不进仓库**：`课程报告.md` 只留在本地（与课程 PPT、讲义一并放在仓库外），仓库只发布代码、数据与实验产物。报告里引用的图表文件都在 `results/` 与 `docs/figures/` 下，按需自行取用。
2. 课程材料（PPT、讲义）已移到仓库外的 `../_课程材料_报告与PPT/`，不要一起提交；如需公开，请先确认课程要求。

## 许可与复用

这是课程作业，**未附 LICENSE 文件**，因此默认保留所有权利。若要在课程之外复用代码或数据，请先联系作者并在文档中注明出处；用于教学演示时请保留"数据自建 / 结果为代理指标"的边界说明，避免把模拟结果当作真实评测。

## 环境变量

| 变量 | 作用 | 缺省行为 |
|---|---|---|
| `RAG_OLLAMA_MODEL` | 视图五使用哪个本机 Ollama 模型 | 不设置则不调用模型，只做检索 + 摘录 |
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | 搜索层 `LLMJudge` 的外部模型端点 | 不设置时 `/api/search` 传 `use_llm: true` 返回 400 并提示缺少变量 |

端口用命令行参数：`python app.py --port 8767`。

---

问题排查、演示脚本与逐视图操作说明见 [docs/使用说明.md](docs/使用说明.md)；实验细节见 [docs/实验报告.md](docs/实验报告.md) 与 [fewshot/README.md](fewshot/README.md)。
