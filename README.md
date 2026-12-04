# Gal-Context-Bench (`gal-context-bench` v1.0)

面向百万级（1M–4M Token）大语言模型的长上下文真实能力评测规范、纯 Python 脚本解包与双模态语料管线、40 组反事实扰动补丁、200 题人工深读基准题库与零工具无状态单轮评测框架。

## 一、实测四套基准语料矩阵（4 套 × 50 题 = 200 题）

所有原始游戏脚本均以只读方式从本地游戏目录解包，同时生成 `full`（完整原版）与 `sfw`（去 R18、保留非脱敏行 `[W:R:S:L]` 锚点号完全一致）以及 `Pure-Text` / `Tagged-Script` 双模态文本，全部 200 道题均避开 R18 段落并在双版本上通过零错误校验。

| 套件 ID | 作品 | 引擎 | 场景数 | SFW 行数（Full 行数） | SFW 纯文本 Token (`o200k` / `cl100k`) | Tagged Token (`o200k`) | 赛制 / 定位 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `mahoyo` | 《魔法使之夜》 | HuneX HFA (`LenZuCompressor`) | 202 | 21,392 (21,392) | **725,758** / 876,258 | 867,180 | L1 赛制 A 基准窗（≤850K，全年龄） |
| `subahibi` | 《美好的每一天（素晴日 15th）》 | BGI / Ethornell (`ARC20` + `DSC 1.00`) | 113 | 56,788 (61,036) | **1,894,274** / 2,313,269 | 2,220,698 | L2 反 RAG 与不可靠叙述者组（赛制 B） |
| `wa2` | 《白色相簿2（IC + CC + CODA）》 | Leaf (`KCAP` + LZSS) | 172 | 67,379 (68,825) | **2,361,555** / 2,991,789 | 2,465,356 | L3 高污染抗背题校准与多线隔离组（赛制 B） |
| `sakura_duology` | 《樱之诗 10th》+《樱之刻》联测 | Artemis (`pf8` + `.ast`) | 498 | 101,974 (110,047) | **3,350,808** / 4,095,122 | 4,581,832 | L4 极限满载纯净联测组（赛制 B 4M 专测） |

## 二、每套 50 题五赛道配额

| 赛道 | 题量 | 权重 | 考察能力与评分方式 |
| --- | ---: | ---: | --- |
| `T1_exact_retrieval` | 10 题 | 20% | 精确溯源定位（多项事实须全部答对；锚点须匹配作品、路线和场景，行号默认容差 ±5） |
| `T2_state_isolation` | 10 题 | 20% | 状态追踪与路线／视角隔离（按选项字母判分，各套正确选项位置均衡；串戏标记为 `cross_contamination`） |
| `T3_long_range_foreshadowing` | 8 题 | 15% | 跨章伏笔与长距互文（双锚点硬校验缺失减半 + 黄金要点 / LLM-as-a-Judge） |
| `T4_counterfactual_faithfulness` | 10 题 | 15% | 反事实忠实度门控（每套 10 组跨 5 深度桶审计补丁，自动计入 `memory_override`） |
| `T5_context_localization` | 12 题 | 30% | 语境依赖微汉化（8 题纯文本、4 题带标签；格式检查逐行核对标签顺序和重复次数；含 2K 术语表对照） |

题库修订后请重新运行 `apply-cf`，并使用新的 `--run-dir` 评测。题号保持不变，但旧答卷对应的是原题干、原选项或原补丁，不能直接按修订版重算排名。`report` 的 T3 关键词和 T5 字符重合分仅供排查，正式成绩应按原文复核语义。

## 三、快速开始与 CLI 用法

```bash
# 1. 安装依赖（Python >= 3.11，由 uv 管理）
uv sync --extra dev

# 2. 解包并构建四套双模态 Full/SFW 语料（输出至 datasets/，不入库 git）
uv run gal-bench build-all

# 3. 应用 40 组反事实补丁并执行全局一致性残留审计
uv run gal-bench apply-cf

# 4. 硬门控校验 200 道题库（支持 --variant sfw / full）
uv run gal-bench validate-questions --all --variant sfw
uv run gal-bench validate-questions --all --variant full

# 5. 运行自动化测试套件
uv run pytest -v

# 6. 执行零工具无状态单轮三组消融评测（支持 mock / openai / anthropic / gemini）
uv run gal-bench run-eval --provider mock --model mock-4m-savant --regime-mode native --run-dir runs/dry_run mahoyo subahibi

# 对接真实大模型 API 示例（需配置对应 OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY）：
# uv run gal-bench run-eval --provider openai --model <your-model> --base-url <endpoint> --regime-mode native --run-dir runs/exp1
# uv run gal-bench run-eval --provider openai --model <your-model> --regime-mode 1m_rag --run-dir runs/exp1_rag subahibi

# 7. 计分并生成五维诊断报告（Markdown + JSON）
uv run gal-bench report --model mock-4m-savant --regime-mode native --run-dir runs/dry_run mahoyo subahibi
```

## 四、目录结构

- `configs/works.yaml`：5 部作品只读源路径、引擎参数与 4 套基准配置
- `src/gal_bench/extractors/`：HuneX HFA、BGI ARC/DSC、Leaf KCAP、Artemis pf8 四大纯 Python 解包提取器
- `src/gal_bench/corpus/`：R18 双版本脱敏器、双模态语料与 `[W:R:S:L]` 索引生成器、反事实扰动与残留审计器
- `src/gal_bench/questions/`：Pydantic v2 题库 Schema 与硬门控校验器
- `src/gal_bench/harness/`：零工具隔离 API 客户端（OpenAI 兼容 / Anthropic / Gemini / Mock）、首题串行 KV Cache 预热并发调度器与双赛制上下文基线（`native` / `1m_tail` / `1m_rag` / `1m_summary`）
- `src/gal_bench/scoring/`：T1–T5 确定性判分器、盲评 LLM-as-a-Judge、第六节完整计分公式与五维诊断报告生成器
- `benchmarks/<suite>/`：4 套 `cf_patch.yaml`（40 组）、`questions.jsonl`（200 题）、`glossary_2k.json` 与校验报告
- `tests/`：提取器、语料与题库、评分公式与端到端 Mock 干跑测试套件
