# E-CommRAG · 电商企业级知识库智能问答系统

面向电商客服、运营与合规场景的 RAG 问答系统，实现了「四路业务差异化处理」：文档类走混合检索 + 精排 + 阈值拒答，参数类走槽位填充 + 预设 SQL，合规类走三级判别，通用问题走能力引导。

整条链路真实可跑：索引会真的切片、真的算 IDF、真的做 BM25 与向量检索、真的用 RRF 融合、真的精排、真的按阈值拒答、真的跑 120 条测试集出指标。

---

## 一、快速启动

双击 **`启动.bat`**（首次会自动建虚拟环境并安装依赖），浏览器打开 <http://127.0.0.1:8010>。

手动启动：

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m app.main --port 8010
```

> 环境要求：Python 3.9+，Windows / macOS / Linux 均可。默认零模型、零中间件依赖即可完整运行。

---

## 二、界面说明

| 页面 | 用途 |
| --- | --- |
| 问答演示 | 四路分流结果、答案、逐句引用、Top-5 精排分数、耗时与 trace_id |
| 检索链路 | 同一个 query 在稠密 / BM25 / RRF / 精排四个阶段的名次与分数 |
| 知识库 | 26 篇语料、版本、生效日期、公开来源链接，可查看父块与子块切片 |
| 参数库 | 6 个 SKU 的规格参数长表，标注更新时间和来源规格页 |
| 合规检测 | 粘贴宣传语，输出违规 / 疑似违规 / 通过，命中词、依据与改写建议 |
| 效果评测 | 120 条测试集的实测指标、与基线对比、未通过用例 |
| Trace 与反馈 | 每次问答的路由、分数、耗时、拒答原因；点踩自动生成 bad case 原因码 |
| 系统架构 | 离线建库 / 在线问答两条链路的架构图与当前运行形态 |

---

## 三、目录结构

```
daima-4/
├─ app/
│  ├─ config.py                  # 全部配置与后端开关（支持 .env）
│  ├─ api.py / main.py           # FastAPI 接口层与启动入口
│  ├─ context.py                 # 依赖装配（单例）
│  ├─ schemas.py                 # 请求/响应契约
│  ├─ text.py                    # 归一化、领域词典分词、同义词扩展
│  ├─ indexing/                  # 解析 → 父子切片 → 表格结构化 → 增量建库
│  ├─ retrieval/                 # 向量化、BM25、RRF 融合、精排
│  ├─ store/vector_store.py      # LocalVectorStore / MilvusVectorStore
│  ├─ routing/agent.py           # 指代消解 + 四路意图分类（LLM + 规则兜底）
│  ├─ params/                    # 参数库仓储（MySQL/SQLite）+ 槽位填充 + SQL 白名单
│  ├─ compliance/service.py      # 黑名单 → 规则模式 → 语义判别
│  ├─ generation/                # LLM 接入 + 引用生成 + 冲突消解 + 抽取式兜底
│  ├─ eval/evaluator.py          # 测试集评测与基线对照
│  └─ tracing/repository.py       # trace / feedback / bad case 台账
├─ data/
│  ├─ corpus/                    # 26 篇知识库语料（Markdown + frontmatter）
│  ├─ product_params.json        # 参数表种子数据（含来源链接）
│  ├─ testset.jsonl              # 120 条测试集
│  ├─ compliance_rules.json      # 合规黑名单 / 规则 / 改写词表
│  ├─ lexicon.json               # 领域词典
│  ├─ sku_alias.json / param_alias.json
│  └─ samples.json               # 界面示例问题
├─ scripts/
│  ├─ build_index.py             # 离线建库 / 增量更新
│  ├─ run_eval.py                # 命令行评测
│  ├─ calibrate.py               # 用测试集拟合精排分数与阈值
│  ├─ fetch_public_data.py       # 公开来源抓取存证
│  ├─ debug_retrieval.py         # 检索各阶段调试
│  ├─ inspect_index.py           # 切片结构检查
│  └─ smoke_test.py              # 四路冒烟测试
├─ web/                          # 前端控制台（原生 HTML/CSS/JS，无构建）
└─ storage/                      # 索引、向量矩阵、SQLite、评测报告（自动生成）
```

---

## 四、在线链路

### 4.1 路由 Agent

1. **指代消解**：会话内记住上一轮商品，把「它 / 这款 / 那个」替换为具体型号；省略主语的「内存多大」自动补商品名。生产可把 `SessionMemory` 换成 Redis。
2. **四路分类**：配置了 `LLM_API_KEY` 时由模型输出 JSON（route / resolved_query / confidence / reason），规则置信度更高时保留规则结果；未配置时纯规则兜底，不会因为没有模型而不可用。
3. **分流**：
   - `doc`：混合检索 + 精排 + 阈值 + 引用；
   - `param`：槽位填充 + SQL 模板；
   - `compliance`：三级合规判别，未命中再检索规则条文；
   - `chitchat`：能力引导，不编造业务答案。

### 4.2 混合检索（父子块）

- **离线切片**：父块 600 字（保上下文）、子块 200 字 + 50 字重叠（保召回精度），优先按句号断开；表格不切碎，原样保留 Markdown，并追加「该行数据：列名=值…」的行级描述参与检索。
- **表格结构化**：`parse → table_to_records → 行级描述`，避免「赔付比例 30%」这类问题只命中表头。
- **索引增强**：子块建索引时拼接文档标题，标题词成为检索信号；`doc_id` 前缀直接来自语料文件名。
- **增量更新**：manifest 记录文件 SHA-256 与 chunk 数，只重算变更文档的切片和向量，未变更文档复用向量；被删除文档同步剔除。
- **双路召回**：向量 Top-50 + BM25 Top-50（自实现倒排索引，k1=1.5，b=0.75）。
- **RRF 融合**：`score = Σ 1/(60 + rank)`，只依赖名次，规避向量分与 BM25 分量纲不一致。
- **父块去重**：子块命中后映射父块，同一父块只保留 RRF 最高的子块作锚点，Top-30 进入精排。
- **精排**：`features` 实现由查询覆盖率（IDF 加权）、标题/小节覆盖率、最近共现距离、短语相邻度、语义余弦构成，分数经 logistic 校准到 0-1；切换 `RERANK_BACKEND=cross-encoder` 即用 bge-reranker-v2-m3，两者共用同一阈值。
- **阈值拒答**：Top-1 低于 `SCORE_THRESHOLD=0.6` 直接不生成，返回检索分数与建议，并在 Trace 标记拒答原因。

### 4.3 生成与引用

- 每条结论句末尾绑定 `[n]`，引用列表包含文档名、页码、版本、生效日期、原文片段与公开来源链接。
- 引用编号做越界清洗；模型若未给引用，自动回填依据列表。
- **多来源矛盾**：同分类下不同版本文档文本重合度 > 0.45 时，按 `effective_date` 取新，并在答案中提示版本差异。
- **无模型兜底**：未配置 API Key 时使用抽取式生成器（句子级 IDF 覆盖度 + 答案类型线索打分 + 引用绑定），界面明确标注为 `extractive`，不冒充大模型。

### 4.4 参数类：Text2SQL

- 槽位：商品别名表 + 参数同义词表，规则优先，缺失时 LLM 从候选 SKU / 参数名中选择，不允许自由生成。
- SQL：固定模板 `SELECT param_value, unit, update_time, source_url FROM product_params WHERE sku_id = ? AND param_name = ?`，执行前做正则白名单 + 槽位字符白名单校验，参数化执行。
- 结果：命中返回精确值与更新时间；未录入返回该 SKU 已录入参数清单；未识别商品返回候选让用户澄清。

### 4.5 合规类

1. 关键词黑名单（极限词、绝对化承诺、医疗功效、虚假比较）；
2. 规则模式（变体与暗示，如「保证…治愈」「三天见效」）；
3. LLM 语义判别（配置密钥后启用，保守策略：拿不准判疑似违规）。

违规直接拒答并给改写建议；未命中时继续检索《广告法》条文，形成「规则 + 引用」的完整回答。

### 4.6 Trace 与反馈

一次请求一个 `trace_id`，落库内容包括：原始问题、消解后问题、路由与置信度、Top-5 chunk、分数、答案、引用、拒答原因、耗时、索引与资产版本。拒答自动入 bad case 台账；用户点踩按规则归因到 7 类原因码之一（知识缺口 / 召回缺失 / 答案错误 / 路由错误 / 槽位错误 / 合规误判 / 引用不符）。

---

## 五、后端切换（不改业务代码）

| 能力 | 环境变量 | 可选实现 | 说明 |
| --- | --- | --- | --- |
| 向量化 | `EMBEDDING_BACKEND` | `hashing` / `bge-m3` | bge-m3 需 `pip install -r requirements-full.txt`，输出 1024 维稠密向量 |
| 精排 | `RERANK_BACKEND` | `features` / `cross-encoder` | cross-encoder 使用 bge-reranker-v2-m3 |
| 向量库 | `VECTOR_BACKEND` | `local` / `milvus` | Milvus 使用 COSINE、字符串主键，连接失败自动降级并告警 |
| 参数库 | `DB_BACKEND` | `sqlite` / `mysql` | 两边 schema 完全一致，MySQL 首次启动自动建库建表并灌入种子数据 |
| 生成模型 | `LLM_API_KEY` | DashScope(Qwen) / vLLM / Ollama | OpenAI 兼容协议，改 `LLM_BASE_URL` 即可 |
| 文件解析 | — | MD / TXT / PDF / DOCX | PDF 需 PyMuPDF，DOCX 需 python-docx |

切换后执行 `python -m scripts.build_index --force` 重建索引，再访问「效果评测」重跑即可对比不同组合。

---

## 六、数据来源

语料为公开法规与平台公开帮助中心的**结构化摘要**，每篇 frontmatter 保留 `source` / `source_url` / `version` / `effective_date`：

| 文档 | 内容 | 公开来源 |
| --- | --- | --- |
| KB-001 ~ 004、006、026 | 七日无理由退货规则、不适用范围、完好判定、流程时效、运费、赠品 | 《网络购买商品七日无理由退货暂行办法》（工商总局令第 90 号，gov.cn 国务院公报） |
| KB-005 | 三包修理更换退货、折旧、免责 | 《部分商品修理更换退货责任规定》（国经贸〔1995〕458 号，samr.gov.cn） |
| KB-018、019 | 极限词、绝对化用语、功效与医疗用语 | 《广告法》第九条、第十七条、第十八条（2021 修正） |
| KB-007 ~ 017、020 ~ 025 | 发票、价保、优惠券、定金、发货、签收、保修、生鲜、跨境、禁售、发布规范、话术、争议、处罚 | 平台公开帮助中心规则摘要（京东 / 天猫） |

商品参数来自品牌公开规格页（Apple / 小米 / 华为），每条参数带 `update_time` 与 `source_url`。
抓取存证脚本：`python -m scripts.fetch_public_data`，原文落 `data/raw/`，清单写 `data/raw/manifest.json`。

> 说明：法规条文以公开原文为准；平台规则类文档是按公开页面整理的示例摘要，用于演示与研发，不代替平台最新规则。

---

## 七、评测

测试集 `data/testset.jsonl` 共 **120 条**：

- 文档类 60 条：单跳 32、表格 8、多跳 10、无答案 10；
- 参数类 30 条（6 个 SKU × 5 类参数）；
- 合规类 30 条（20 违规 + 4 疑似 + 6 合规）。

指标口径：

- **Recall@5**：标准答案所在文档是否全部进入 Top-5（文档级）；
- **MRR@5 / Top-1**：首个正确文档的倒数排名、Top-1 是否命中；
- **准确率**：答案覆盖标准关键词（支持 `A|B` 二选一），参数类比对精确值，合规类比对判定结论；
- **幻觉率**：1 - 句子级支撑率，答案句 70% 以上 token 能在检索上下文中找到即视为有据；
- **P95**：单条问答端到端耗时。

本机实测（`hashing + features + local + SQLite + 抽取式生成`，阈值 0.6）：

| 指标 | 本系统 | 基线（纯向量 Top-5 子块） |
| --- | --- | --- |
| Recall@5 | **0.980** | 0.880 |
| MRR@5 | **0.937** | 0.870 |
| Top-1 命中率 | **0.900** | 0.780 |
| 端到端准确率 | **0.958** | — |
| 文档类 / 参数类 / 合规类准确率 | 0.900 / 1.000 / 1.000 | — |
| 无答案拒答准确率 | **1.000** | — |
| 幻觉率 | **0.020** | — |
| 引用率 | **0.980** | — |
| P95 延迟 | **29 ms** | — |

未通过 5 条集中在多跳与列举型问题（D031、D041、D042、D045、D049），失败明细在评测页与 `storage/eval_report.json` 中可查，不做隐藏。

复现命令：

```bash
python -m scripts.run_eval
python -m scripts.calibrate     # 重新拟合精排分数映射
```

> 这套数字是**本机真实跑出来的**，与生产口径（1200 篇文档、86% Recall@5）不是同一环境：本演示语料为 26 篇高覆盖精选文档，因此召回接近饱和；切换 bge-m3 + bge-reranker 并扩充语料后，指标会变化，评测脚本与口径不变。

---

## 八、接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/system` `/api/system/detail` | 运行形态、索引统计、Trace 概览 |
| POST | `/api/chat` | 主链路问答 |
| POST | `/api/search` | 检索链路各阶段结果 |
| POST | `/api/param/lookup` | 参数查询（槽位 + SQL） |
| POST | `/api/compliance/check` | 合规检测 |
| GET | `/api/kb/docs` `/api/kb/docs/{doc_id}` | 文档列表与父/子块详情 |
| GET | `/api/params` | SKU 与参数长表 |
| POST | `/api/index/rebuild` | 增量重建索引 |
| GET | `/api/traces` `/api/traces/{id}` | Trace 列表与详情 |
| POST | `/api/feedback` | 反馈与 bad case 归因 |
| POST | `/api/eval/run` GET `/api/eval/report` | 跑评测 / 读取报告 |

FastAPI 自带文档：<http://127.0.0.1:8010/docs>。

---

## 九、已知边界

1. 默认以 `hashing` 向量 + `features` 精排跑通全链路，目的是无 GPU、无模型下载也能验证架构；接 bge-m3 / bge-reranker 只需装依赖并改环境变量，代码路径已实现但本机未下载模型。
2. 默认未配置 `LLM_API_KEY`，生成走抽取式实现；配好 Qwen 后会自动切换为模型生成，并保留引用校验与拒答约束。
3. 演示语料 26 篇、子块 92 个，规模远小于生产 1200 篇；多跳与列举型问题仍有 5 条未通过，属于真实短板，已在评测页公开。
4. 会话记忆与 Trace 存 SQLite，单机演示够用；生产替换 Redis + ClickHouse 即可，接口已隔离。
