# create-skill-agent 设计文档

- 日期：2026-05-06
- 作者：协同设计（user + Claude Code）

## 1. 背景与目标

构建一个基于 LangGraph (Python) 的 agent，复刻 [anthropics/skills/skill-creator](https://github.com/anthropics/skills/tree/main/skills/skill-creator) 的核心工作流：通过多轮访谈了解用户意图、自动起草 Claude skill 文件、与用户多轮 review 直至确认、最后落盘并通过 API 返回。

agent 部署为 LangGraph Server（HTTP API），由其它系统或 UI 调用；不直接面向终端用户的 CLI。

## 2. 范围

### v1（本设计覆盖）

- 多轮 interview 收集 skill intent
- 一次性 generate 生成完整 skill 文件 map（SKILL.md + scripts/ + references/ + assets/）
- 多轮 review 循环，直到用户 approve 或达到上限
- 终态：file map 写入 state；可选写盘到 `output_dir`

**v1 不做：**

- skill-creator 的 evaluation / benchmark / description optimization
- skill 打包成 `.skill` 文件
- 多用户鉴权、计费、审计

### v2 扩展点（设计预留）

完整 skill-creator 流程将以**新增子图**的方式插入主图，不改动 v1 已有节点：

```
interview_sg → generate → [make_evals_sg] → [run_evals_sg] → [grade_sg] → review_sg → [optimize_description_sg] → [package_node] → END
```

State schema 通过追加 optional 字段向后兼容。

## 3. 架构总览

### 主图

```
START → interview_sg → generate → review_sg → persist → END
         (subgraph)    (node)     (subgraph)   (node)
```

| 节点 | 类型 | 职责 |
|---|---|---|
| `interview_sg` | 子图 | 多轮访谈循环，收集结构化 `intent` |
| `generate` | 节点 | 单次 LLM 调用，产出完整 file map |
| `review_sg` | 子图 | 多轮 review 循环，直到 `approved` 或达上限 |
| `persist` | 节点 | 写 final state；按配置写盘 |

### LangGraph 平台特性

- **Checkpointer**：用 LangGraph Server 默认配置（dev = SQLite，prod = Postgres），让 `interrupt() / Command(resume=)` 跨 HTTP 请求工作
- **`init_chat_model`**：模型字符串可配置，支持 anthropic / openai / 其它 provider 切换
- **子图 state**：v1 子图直接使用主图 state schema；v2 评测相关子图视情况引入独立 schema + input/output mapping

### 选型理由

- **专用流程写死在图节点里**（vs 通用 skill runner）：skill-creator 的"智能"主要在工作流结构上，把它编译进图比让模型每步重新解读 SKILL.md 更可控、更省 token
- **子图嵌套**（vs 扁平大图 / 全展开节点）：为 v2 完整 skill-creator 工作流预留扩展空间，新增的"评测"和"description 优化"两个阶段各自含循环和并行 fan-out，封装成子图后主图始终保持"阶段流水线"的可读性

## 4. State Schema

```python
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class SkillIntent(TypedDict):
    name: str                    # skill 目录名 (kebab-case)
    description: str             # frontmatter description
    triggers: list[str]          # 应触发场景
    inputs: str                  # 期望输入
    outputs: str                 # 期望输出
    edge_cases: list[str]
    dependencies: list[str]      # 工具 / 库 / 外部资源
    needs_scripts: bool
    needs_references: bool
    needs_assets: bool


class State(TypedDict):
    # ---- Configuration（thread 启动时传入，整图只读）----
    model_name: str              # init_chat_model 字符串
    output_dir: str | None       # 设了则写盘
    max_revisions: int           # review 循环次数上限，默认 10

    # ---- Interview 阶段 ----
    interview_messages: Annotated[list[BaseMessage], add_messages]
    intent: SkillIntent | None
    interview_complete: bool

    # ---- Generate 阶段 ----
    skill_files: dict[str, str]  # {"SKILL.md": "...", "scripts/run.py": "..."}

    # ---- Review 阶段 ----
    review_messages: Annotated[list[BaseMessage], add_messages]
    approved: bool
    revision_count: int          # 计数；达到 max_revisions 强制退出

    # ---- Persist 阶段输出 ----
    persisted_paths: list[str]   # 实际写盘的绝对路径，没写盘则空
    persist_error: str | None    # 写盘失败时记录错误，不阻塞流程
```

### 设计取舍

- **interview / review 两份独立 message 列表**：阶段隔离，trace 清晰；两阶段 prompt 完全不同，混在一起反而要加 tag 区分
- **`intent` 结构化 + transcript 双留**：结构化版给 generate 用稳定；原始 transcript 兜底未结构化的细节
- **`skill_files` 整文件 map，每次修订全量替换**：不做 patch；token 成本可控（SKILL.md 通常 <500 行），逻辑简单
- **`max_revisions` 默认 10**：防止 review 循环失控

## 5. 子图与节点细节

### 5.1 `interview_sg` 子图

```
SUB_START → ask_or_finalize ──[finalize]──→ SUB_END
                  │
                  └─[ask]──→ wait_answer (interrupt) ──┐
                                                        │
                  └────────────────────────────────────┘
```

- **`ask_or_finalize`**：单次 LLM 调用，绑定两个 tool：
  - `ask_question(text: str)`：还需追问
  - `finalize_intent(intent: SkillIntent)`：信息够了，输出结构化 intent
- **`wait_answer`**：`interrupt({"type": "question", "content": <last AI message>})`，恢复时把答案拼成 `HumanMessage`
- **Conditional edge**：`interview_complete == True` 时退出子图

System prompt 派生自 skill-creator SKILL.md 中"Interview & Research"段（要点：覆盖 triggers / inputs / outputs / edge cases / dependencies；未明确就追问；不假设；多用 multiple choice 风格的问题）。

### 5.2 `generate` 节点

一次 LLM 调用，绑定一个 tool：

```python
@tool
def produce_skill_files(files: list[FileEntry]):
    """FileEntry = {path: str, content: str}"""
```

- 输入：结构化 `intent` + 原始 `interview_messages` 兜底
- 强制 tool call 输出，避免模型把 SKILL.md 包在 markdown fence 里或加多余解释
- 输出写入 `skill_files`，重置 `revision_count = 0`

### 5.3 `review_sg` 子图

```
SUB_START → present_and_wait (interrupt) → classify_feedback ──[approved]──→ SUB_END
                       ▲                          │
                       │                       [revise]
                       │                          ▼
                       └────────── revise ───────┘
```

- **`present_and_wait`**：`interrupt({"type": "review", "files": skill_files, "revision_count": ...})`，等用户反馈
- **`classify_feedback`**：小 LLM 调用，绑定 `approve()` 和 `request_revision(notes: str)` 两个 tool，把用户回复（"lgtm" / "ship it" / "description 太空" / ...）分类
- **`revise`**：LLM 调用，输入 = 现有 `skill_files` + 用户反馈 + 原 intent，输出新版 file map（同 `produce_skill_files` tool），`revision_count += 1`
- **Conditional edge**：
  - `approved == True` → 退出
  - `revision_count >= max_revisions` → 退出（强制收敛）
  - 否则 → `revise`

### 5.4 `persist` 节点

```python
def persist(state: State) -> dict:
    paths = []
    err = None
    if state.get("output_dir"):
        try:
            root = Path(state["output_dir"]) / state["intent"]["name"]
            for rel, content in state["skill_files"].items():
                full = root / rel
                full.parent.mkdir(parents=True, exist_ok=True)
                full.write_text(content)
                paths.append(str(full))
        except OSError as e:
            err = str(e)
    return {"persisted_paths": paths, "persist_error": err}
```

无论是否写盘，最终 state 里 `skill_files` 都已齐全 —— API 调用方拿 final state 即可读到内容。

## 6. Prompt 设计

四份 prompt 放在 `prompts/*.md` 独立文件，启动时读入：

| 文件 | 用途 |
|---|---|
| `interview_system.md` | `ask_or_finalize` 的 system prompt，指导提问策略和 finalize 时机 |
| `generate_system.md` | `generate` 节点 system prompt，指导生成 SKILL.md frontmatter、章节结构、scripts/references/assets 何时生成 |
| `classify_system.md` | `classify_feedback` 节点 system prompt，二分类（approve / revise） |
| `revise_system.md` | `revise` 节点 system prompt，指导基于反馈做最小化修改 |

改 prompt 不需动代码。v2 加 evals / description optimization 时复用同一目录约定。

## 7. 模块结构

```
create-skill-agent/
├── pyproject.toml
├── langgraph.json
├── .env.example
├── docs/superpowers/specs/
├── src/create_skill_agent/
│   ├── __init__.py
│   ├── graph.py                # build_graph() + 顶层 graph 对象
│   ├── state.py                # State / SkillIntent
│   ├── config.py               # AgentConfig（从 env 读配置）
│   ├── llm.py                  # init_chat_model 包装、prompt 加载
│   ├── tools.py                # 5 个 tool schema
│   ├── subgraphs/
│   │   ├── __init__.py
│   │   ├── interview.py        # build_interview_subgraph(model)
│   │   └── review.py           # build_review_subgraph(model)
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── generate.py
│   │   └── persist.py
│   └── prompts/
│       ├── interview_system.md
│       ├── generate_system.md
│       ├── classify_system.md
│       └── revise_system.md
└── tests/
    ├── conftest.py             # FakeChatModel fixtures
    ├── test_interview_subgraph.py
    ├── test_generate_node.py
    ├── test_review_subgraph.py
    ├── test_persist_node.py
    └── test_end_to_end.py
```

### 关键约定

- 子图 builder 是函数：`build_interview_subgraph(model) -> CompiledGraph`，便于注入 mock 模型做单元测试
- `graph.py` 顶层暴露 `graph = build_graph()`，`langgraph.json` 直接引用
- prompts 通过 `importlib.resources` 读取，作为包数据分发

## 8. 配置与 API 契约

### 环境变量

```bash
ANTHROPIC_API_KEY=...
SKILL_AGENT_MODEL=anthropic:claude-sonnet-4-6  # init_chat_model 字符串
SKILL_AGENT_OUTPUT_DIR=./out                   # 可选；不设则不写盘
SKILL_AGENT_MAX_REVISIONS=10                   # 可选；默认 10
```

### `langgraph.json`

```json
{
  "dependencies": ["."],
  "graphs": {
    "create_skill": "./src/create_skill_agent/graph.py:graph"
  },
  "env": ".env"
}
```

启动开发服务器：`langgraph dev`（默认 http://localhost:2024）。

### 客户端交互

```python
from langgraph_sdk import get_client
from langgraph_sdk.schema import Command

client = get_client(url="http://localhost:2024")
thread = await client.threads.create()

# Run 1：触发首个 interview 问题
async for ev in client.runs.stream(
    thread_id=thread["thread_id"],
    assistant_id="create_skill",
    input={},
):
    ...

# 中断 payload 类型：
# {"type": "question", "content": "What should this skill do?"}
# {"type": "review", "files": {...}, "revision_count": 1}

# Run 2：用户答完后 resume
async for ev in client.runs.stream(
    thread_id=thread["thread_id"],
    assistant_id="create_skill",
    command=Command(resume="It should help me set up env files."),
):
    ...
```

### 契约总结

- 输入：`{}`（首次）或 `Command(resume=<str>)`
- 中断事件 `type` ∈ `{"question", "review"}`
- 终态：`skill_files: dict[str, str]` + `persisted_paths: list[str]` + `persist_error: str | None`

## 9. 错误处理

| 失败场景 | 处理 |
|---|---|
| 模型 API 网络/限流 | LangChain `with_retry()`，指数退避，最多 3 次 |
| 模型未调 tool / 调错 tool | 单次再询问（"call exactly one of the available tools"），仍失败则节点 raise，thread 进入 error 状态 |
| `produce_skill_files` 输出缺 `SKILL.md` | 视为模型出错，单次重试；仍缺则 raise |
| `persist` 写盘 IOError | catch，已成功的写入 `persisted_paths`，错误写入 `persist_error`，不阻塞流程 |
| 用户 resume 输入空字符串 | 当作"无反馈"，循环再 interrupt 同样 payload，不调用 LLM |
| 超过 `max_revisions` | 退出 review 子图，`approved=False` 但流程进 persist —— 强制收敛优于死循环 |

不处理（YAGNI）：

- 多用户并发隔离 → LangGraph Server 的 thread_id 已天然隔离
- 鉴权 → 由部署层（Nginx / API Gateway）解决
- 持久化 thread 历史 → checkpointer 自带

## 10. 测试策略

### 单元测试（mock LLM）

用 `langchain_core.language_models.fake_chat_models` 或自定义 `FakeToolCallingChatModel` 注入预编排 tool call 序列。

- `test_interview_subgraph.py`：注入"问 3 个问题然后 finalize"序列，断言 `intent` 字段齐全、`interview_messages` 含 6 条消息
- `test_generate_node.py`：注入返回 `{"SKILL.md": ..., "scripts/foo.py": ...}` 的 tool call，断言 `skill_files` 写入正确
- `test_review_subgraph.py`：(1) 第一次反馈就 approve；(2) 修订一次再 approve；(3) 反复反馈直到达 `max_revisions` 强制退出
- `test_persist_node.py`：用 `tmp_path`，断言文件落盘 + `persisted_paths` 内容；模拟 `OSError` 断言 `persist_error` 写入

### 集成测试（真模型，env gate）

- `test_end_to_end.py` 在 `pytest -m integration` 下运行；起 `graph.ainvoke` 跑简单 skill 创建流程，断言最终 `skill_files["SKILL.md"]` 含合法 frontmatter

### 静态检查

- `pyright` 或 `mypy --strict` 跑 `src/`
- `ruff` lint + format

## 11. 依赖

```toml
[project]
dependencies = [
    "langgraph>=0.2",
    "langchain>=0.3",
    "langchain-anthropic>=0.3",
    "langchain-openai>=0.3",   # 可选 provider
    "pydantic>=2",
    "python-dotenv",
]

[project.optional-dependencies]
dev = [
    "pytest",
    "pytest-asyncio",
    "pyright",
    "ruff",
    "langgraph-cli[inmem]",    # langgraph dev
]
```

## 12. 开放问题

无（设计已闭合）。实施阶段如遇 LangGraph API 与本设计预期不符，将通过修订本文档跟进。
