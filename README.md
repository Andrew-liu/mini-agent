<div align="center">
  <h1>Mini Agent</h1>
  <p>一个完全用于学习的最小 Python Agent</p>
  <p>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"></a>
    <a href="https://github.com/openai/openai-python"><img src="https://img.shields.io/badge/OpenAI-Chat%20Completions-412991?style=for-the-badge&logo=openai&logoColor=white" alt="OpenAI Chat Completions"></a>
    <img src="https://img.shields.io/badge/Agent-Tool%20Calling-7B61FF?style=for-the-badge" alt="Agent Tool Calling">
    <a href="https://pypi.org/project/ddgs/"><img src="https://img.shields.io/badge/Web%20Search-DDGS-brightgreen?style=for-the-badge" alt="DDGS Web Search"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="MIT License"></a>
  </p>

</div>

项目不使用 LangChain、AutoGen 等 Agent 框架，只使用 OpenAI Python SDK 展示 Agent 最核心的工作方式：


```text
用户问题
  -> 调用 OpenAI
  -> 模型决定是否调用工具
  -> Python 执行工具
  -> 将工具结果回填给模型
  -> 再次调用 OpenAI
  -> 模型返回最终答案
```

## 设计目标

- 只支持 OpenAI Chat Completions 风格接口。
- 一次运行只回答一个问题，不提供 REPL 交互模式。
- 核心代码集中在 `agent.py`，便于从上到下完整阅读。
- 记录每一步请求、OpenAI 原始响应、工具调用和工具结果。
- 保留最大执行步数，防止模型无限调用工具。
- 工具实现刻意保持简单，让注意力集中在 Agent 主循环。


## 项目结构

```text
mini-agent/
├── agent.py          # Agent 循环、OpenAI 调用和工具实现
├── requirements.txt # Python 依赖
├── .env.example     # 环境变量示例，仅作参考
├── .gitignore       # 排除本地缓存和密钥文件

└── README.md
```

## 环境要求

- Python 3.10 或更高版本
- OpenAI API Key

## 安装

```sh
python -m pip install -r requirements.txt
```

## 配置

运行前需要通过当前操作系统或 Shell 的环境变量设置方式配置：

| 环境变量 | 必填 | 默认值 | 说明 |
|---|---|---|---|
| `OPENAI_API_KEY` | 是 | 无 | OpenAI API Key |
| `OPENAI_MODEL` | 否 | `gpt-4o-mini` | 默认模型 |
| `OPENAI_BASE_URL` | 否 | OpenAI 官方地址 | OpenAI 兼容接口地址 |


## 运行

默认在上下文估算超过 4000 Token 时自动压缩。下面用存在前后依赖的两次计算稳定地产生多轮工具历史，并把完整过程写入 `compression.log`：

```sh
python agent.py --compact-threshold 100 --keep-recent 2 --log-file compression.log "严格按顺序完成：先计算 123+456；拿到结果后再计算该结果*2；拿到第二次结果后立即给最终答案，不再调用工具。"
```

对照测试时，将阈值设为 `0` 禁用压缩，并写入另一个日志：

```sh
python agent.py --compact-threshold 0 --log-file no-compression.log "严格按顺序完成：先计算 123+456；拿到结果后再计算该结果*2；拿到第二次结果后立即给最终答案，不再调用工具。"
```

## 日志说明

传入 `--log-file` 后，每条日志都会带上完整源码路径、调用行号和函数名，例如：

```text
2026-07-29 15:00:00,000 | INFO | D:\UGit\mini-agent\agent.py:295 | run_agent() | Context size: estimated_tokens=180 threshold=100 messages=4
```


检查压缩时重点搜索以下日志：

```text
Context compaction skipped: ...
Context compacting: estimated_tokens=... summarize=... keep=...
Context compacted: estimated_tokens=... -> ... | messages=... -> ... | summary_chars=...
Context summary:
Step outcome: step=... tool_calls=... answer_chars=...
Agent exhausted: steps=... compactions=... tool_calls=...
```

`Context compacted` 是压缩前后的直接对照，`Context summary` 可检查旧工具结果是否被摘要保留。每轮随后记录的 `OpenAI request messages` 则是模型实际收到的压缩后上下文。

`Agent 在 8 步内没有完成任务` 不表示程序连续 8 次没有收到接口响应，而表示模型在每一步都返回了 `tool_calls`，始终没有返回不含工具调用的最终答案。此时先检查：

1. `compactions=0`：阈值未触发，或当前历史仍是不可拆分的完整工具调用组。
2. `Context summary`：用户目标、关键工具结果和“接下来应直接回答”是否仍被保留。
3. 每条 `Step outcome` 和 `Tool call`：模型是否重复调用同一个工具。
4. 最后一条 `Agent exhausted`：确认总压缩次数、工具调用次数及最终上下文大小。

日志不会输出 `OPENAI_API_KEY`，但会包含用户问题、模型回答和工具结果。处理敏感数据时不要传入 `--log-file`，或在使用后删除日志。


## 核心实现解析

### 1. 工具 Schema

`TOOL_SCHEMAS` 使用 OpenAI function calling 格式向模型描述工具。模型只能看到工具名称、说明和参数结构，看不到 Python 函数源码。

本项目提供三个工具：

- `get_current_time()`：返回当前本地时间。
- `calculate(expression)`：使用简洁的 `eval()` 计算表达式，仅供教学。
- `web_search(query)`：通过 `ddgs` 执行真实网页搜索，返回最多 5 条结果。




### 2. 工具注册表

`TOOL_FUNCTIONS` 建立工具名到 Python 函数的映射：

```python
TOOL_FUNCTIONS = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "web_search": web_search,
}

```

模型返回 `calculate` 时，程序通过这个字典找到并执行真正的 Python 函数。

### 3. Agent Loop

`run_agent()` 是项目核心。它维护一个 `messages` 列表，并在每一步调用：

```python
client.chat.completions.create(
    model=model,
    messages=messages,
    tools=TOOL_SCHEMAS,
    tool_choice="auto",
)
```

如果响应中没有 `tool_calls`，模型的文本就是最终答案。如果存在 `tool_calls`，程序执行工具，并追加一条 `role="tool"` 的消息：

```python
{
    "role": "tool",
    "tool_call_id": tool_call.id,
    "content": result,
}
```

下一次请求会携带完整历史，因此模型能看到工具执行结果并继续回答。

### 4. 为什么需要 `tool_call_id`

一次响应可能包含多个工具调用。`tool_call_id` 用于准确关联模型发出的工具请求和 Python 返回的工具结果。

### 5. 为什么需要 `max_steps`

模型可能持续或重复调用工具。`max_steps` 给循环设置明确上限，避免程序无限运行。默认最多执行 8 轮。

### 6. 上下文压缩如何工作

每轮请求模型前，`estimate_tokens()` 使用 JSON 字符数除以 4 粗略估算上下文大小。超过 `--compact-threshold` 后：

1. 始终保留原始 system prompt 和用户最初任务。
2. 把较旧的完整消息组格式化为可读文本。
3. 发起一次不带工具的独立模型调用，让模型生成摘要。
4. 将摘要合并进 system prompt。
5. 原样保留最近 `--keep-recent` 条消息，再继续 Agent Loop。

如果切分点落在 `role="tool"` 上，代码会向前移动到对应的 assistant `tool_calls`，避免破坏 OpenAI 要求的工具调用与工具结果配对。压缩失败时不会中断主任务，而是继续使用原始历史。

这里的 Token 数只是教学用近似值，不等同于模型 tokenizer 的精确计数。当前项目每次运行只处理一个用户问题，因此压缩主要作用于单次任务中不断增长的多轮工具调用历史。

## 如何添加新工具


以新增天气工具为例：

1. 在 `agent.py` 中实现 Python 函数：

```python
def get_weather(city: str) -> str:
    return "这里调用真实天气 API"
```

2. 注册函数：

```python
TOOL_FUNCTIONS["get_weather"] = get_weather
```

3. 在 `TOOL_SCHEMAS` 中增加对应 JSON Schema。

Schema 名称、注册表名称和函数参数必须保持一致。

## 与生产级 Agent 的差距

本项目刻意保持教学性质，没有实现：


1. 流式输出
2. 多轮对话历史
3. 并行工具调用


这些能力很重要，但不属于理解 Agent 最小循环所必需的部分。

## 安全说明

- 不要将 API Key 写入 `agent.py` 或提交到 Git。
- `calculate()` 为了教学简洁性使用了受限命名空间的 `eval()`，仍不应处理不可信输入或用于生产环境。

- 接入文件、Shell、数据库或网络工具时，需要额外增加权限控制、参数验证、超时和隔离机制。
- OpenAI API 调用可能产生费用，请关注所选模型和账户用量。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。你可以自由使用、复制、修改、合并、发布和分发本项目，但需要保留原始版权声明和许可证文本。


