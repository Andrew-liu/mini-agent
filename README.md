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
- 同时支持单次问题和进程内多轮对话历史。
- 核心代码集中在 `agent.py`，便于从上到下完整阅读。
- 将请求、原始响应、工具调用和工具结果写入日志文件。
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

```sh
python agent.py --log-file chat.log
```


## 日志说明

传入 `--log-file` 后，完整执行过程会以 UTF-8 追加写入指定文件。控制台只显示对话内容。每条日志都包含完整源码路径、调用行号和函数名：

```text
2026-07-30 15:00:00,000 | INFO | D:\UGit\mini-agent\agent.py:172 | run_agent() | OpenAI raw response:
```

日志包含：

1. 多轮会话开始、退出和历史重置。
2. 每轮用户输入及当前历史消息数量。
3. 本次发送给 OpenAI 的完整 `messages`。
4. OpenAI SDK 返回的原始响应。
5. 模型要求调用的工具名、参数和执行结果。
6. 每轮最终回答及完成后的历史消息数量。
7. 失败轮次的异常堆栈和历史回滚过程。

如果不传 `--log-file`，程序不会输出过程日志。日志不会记录 `OPENAI_API_KEY`，但会包含完整问题、回答、工具参数及工具结果；`*.log` 已加入 `.gitignore`，仍应妥善保管或及时删除敏感日志。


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

`run_agent()` 是项目核心。单次模式不传历史时，它会新建 `messages`；多轮模式则由 `interactive_loop()` 在会话开始时创建一次列表，并在每个用户轮次中把同一个列表传给 `run_agent()`：

```python
messages = [{"role": "system", "content": SYSTEM_PROMPT}]
run_agent(question, client, model, messages=messages)
```

每轮用户问题、assistant 回复、工具调用和工具结果都会原地追加，因此下一轮能够看到此前的完整对话。随后每个 Agent 步骤调用：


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
    "tool_call_id": tool_call["id"],

    "content": result,
}
```

下一次请求会携带完整历史，因此模型能看到工具执行结果并继续回答。

### 4. 为什么需要 `tool_call_id`

一次响应可能包含多个工具调用。`tool_call_id` 用于准确关联模型发出的工具请求和 Python 返回的工具结果。

### 5. 为什么需要 `max_steps`

模型可能持续或重复调用工具。`max_steps` 给循环设置明确上限，避免程序无限运行。默认最多执行 8 轮。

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

本项目刻意保持教学性质，多轮历史只保存在当前进程内，尚未实现：

1. 流式输出
2. 跨进程会话持久化与恢复
3. 上下文压缩
4. 并行工具调用

这些能力很重要，但不属于理解 Agent 最小循环所必需的部分。


## 安全说明

- 不要将 API Key 写入 `agent.py` 或提交到 Git。
- `--log-file` 会保存完整对话、模型响应和工具结果，不要共享包含敏感信息的日志。
- `calculate()` 为了教学简洁性使用了受限命名空间的 `eval()`，仍不应处理不可信输入或用于生产环境。
- 接入文件、Shell、数据库或网络工具时，需要额外增加权限控制、参数验证、超时和隔离机制。

- OpenAI API 调用可能产生费用，请关注所选模型和账户用量。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。你可以自由使用、复制、修改、合并、发布和分发本项目，但需要保留原始版权声明和许可证文本。


