#!/usr/bin/env python3
"""一个只依赖 OpenAI SDK 的教学版 Mini Agent。

核心流程：用户问题 -> 调用 LLM -> 执行工具 -> 回填工具结果 -> 再次调用 LLM -> 最终答案。
"""

from __future__ import annotations

import argparse
import json
import logging
import os

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable


from ddgs import DDGS
from openai import OpenAI


SYSTEM_PROMPT = (
    "You are a helpful assistant. Use tools when they can improve accuracy. "
    "After receiving tool results, answer the user's question clearly."
)

# 模型看到的是 JSON Schema，而不是下面的 Python 函数本身。
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Return the current local date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculate a basic arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression, for example: (15 + 3) * 2",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current or factual information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords"}
                },

                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]


def get_current_time() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def calculate(expression: str) -> str:
    # 为了突出 Agent 主循环，这里沿用参考项目的极简实现；不要用于生产环境。
    return str(eval(expression, {"__builtins__": {}}, {}))


def web_search(query: str) -> str:
    """执行真实网页搜索，并返回标题、链接和摘要。"""
    results = list(DDGS().text(query, max_results=5))
    return json.dumps(results, ensure_ascii=False, indent=2) if results else "No search results found."


# 工具名是模型输出与本地 Python 函数之间的桥梁。
TOOL_FUNCTIONS: dict[str, Callable[..., str]] = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "web_search": web_search,
}

def execute_tool(name: str, arguments_json: str) -> str:
    """解析模型生成的参数并执行对应工具；错误也作为观察结果返回模型。"""
    try:
        arguments = json.loads(arguments_json)
        if not isinstance(arguments, dict):
            raise ValueError("工具参数必须是 JSON object")
        function = TOOL_FUNCTIONS.get(name)
        if function is None:
            raise ValueError(f"未知工具: {name}")
        return str(function(**arguments))
    except Exception as exc:
        return f"Tool error: {type(exc).__name__}: {exc}"

def _response_dict(response: Any) -> dict[str, Any]:
    """把官方 SDK 对象或兼容接口返回的 JSON 字符串统一转换为字典。"""
    if hasattr(response, "model_dump"):
        return response.model_dump()
    if isinstance(response, dict):
        return response
    if isinstance(response, str):
        try:
            data = json.loads(response)
        except json.JSONDecodeError as exc:
            if response.lstrip().lower().startswith(("<!doctype html", "<html")):
                raise RuntimeError(
                    "接口返回了 HTML 页面而不是 JSON；请检查 OPENAI_BASE_URL，"
                    "OpenAI 兼容地址通常需要以 /v1 结尾"
                ) from exc
            raise RuntimeError(f"接口返回了非 JSON 字符串: {response[:500]}") from exc
        if isinstance(data, dict):
            return data

    raise RuntimeError(f"无法识别接口响应类型: {type(response).__name__}")


def _assistant_message(message: dict[str, Any]) -> dict[str, Any]:
    """只保存下一次 API 请求需要的 assistant 字段。"""
    result: dict[str, Any] = {
        "role": "assistant",
        "content": message.get("content"),
    }
    if message.get("tool_calls"):
        result["tool_calls"] = message["tool_calls"]
    return result


@dataclass
class CompactionResult:
    """一次上下文压缩的结果。"""

    messages: list[dict[str, Any]]
    summary: str = ""
    before_count: int = 0
    after_count: int = 0
    estimated_tokens: int = 0
    after_estimated_tokens: int = 0


    @property
    def compacted(self) -> bool:
        return bool(self.summary)


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """用 JSON 字符数 / 4 粗略估算 Token，仅用于触发教学版压缩。"""
    return sum(
        len(json.dumps(message, ensure_ascii=False, default=str)) // 4
        for message in messages
    )


def _format_messages_for_summary(messages: list[dict[str, Any]]) -> str:
    """把普通消息、工具调用和工具结果转换为适合总结的可读文本。"""
    lines = ["## Conversation History to Summarize"]
    for message in messages:
        role = message.get("role", "unknown")
        content = message.get("content") or ""
        lines.append(f"[{role}] {content}")

        for tool_call in message.get("tool_calls") or []:
            function = tool_call.get("function") or {}
            lines.append(
                f"[tool call] {function.get('name', '?')}"
                f"({function.get('arguments', '{}')})"
            )
        if role == "tool":
            lines.append(
                f"[tool result {message.get('tool_call_id', '?')}] {content}"
            )
    return "\n".join(lines)


def compact_messages(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    keep_recent: int = 4,
    max_summary_input_tokens: int = 8000,
) -> CompactionResult:
    """用一次独立模型调用总结旧历史，并保留系统、首个问题和最近消息。

    最近消息从完整的 assistant/tool 调用组边界开始保留，避免只留下
    ``role=tool`` 而丢失与其对应的 assistant ``tool_calls``。
    """
    before_count = len(messages)
    estimated = estimate_tokens(messages)
    if before_count <= 3:
        logging.info(
            "Context compaction skipped: messages=%d, no old history to summarize",
            before_count,
        )
        return CompactionResult(
            messages,
            before_count=before_count,
            after_count=before_count,
            estimated_tokens=estimated,
            after_estimated_tokens=estimated,
        )

    prefix = messages[:2]  # system prompt + original user task

    history = messages[2:]
    split = max(0, len(history) - max(1, keep_recent))

    # 如果切分点落在工具结果中，向前移动到对应的 assistant 工具调用。
    while split > 0 and history[split].get("role") == "tool":
        split -= 1

    messages_to_summarize = history[:split]
    kept_messages = history[split:]
    if not messages_to_summarize:
        logging.info(
            "Context compaction skipped: messages=%d, all history belongs to the recent/tool-call group",
            before_count,
        )
        return CompactionResult(
            messages,
            before_count=before_count,
            after_count=before_count,
            estimated_tokens=estimated,
            after_estimated_tokens=estimated,
        )

    summary_input = _format_messages_for_summary(messages_to_summarize)

    max_chars = max_summary_input_tokens * 4
    if len(summary_input) > max_chars:
        summary_input = summary_input[-max_chars:]

    logging.info(
        "Context compacting: estimated_tokens=%d summarize=%d keep=%d",
        estimated,
        len(messages_to_summarize),
        len(kept_messages),
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Summarize the earlier agent conversation concisely. Preserve the "
                    "user goal, tool calls, tool results, key facts, and unfinished work."
                ),
            },
            {"role": "user", "content": summary_input},
        ],
    )
    payload = _response_dict(response)
    try:
        summary = (payload["choices"][0]["message"].get("content") or "").strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("上下文压缩响应缺少 choices[0].message") from exc

    if not summary:
        logging.warning("Context compaction skipped: model returned an empty summary")
        return CompactionResult(
            messages,
            before_count=before_count,
            after_count=before_count,
            estimated_tokens=estimated,
            after_estimated_tokens=estimated,
        )

    compacted_system = dict(prefix[0])
    compacted_system["content"] = (
        f"{prefix[0].get('content', '')}\n\n"
        f"[Earlier conversation summary]\n{summary}"
    )
    compacted_messages = [compacted_system, prefix[1], *kept_messages]
    after_estimated = estimate_tokens(compacted_messages)

    logging.info(
        "Context compacted: estimated_tokens=%d -> %d | messages=%d -> %d | summary_chars=%d",
        estimated,
        after_estimated,
        before_count,
        len(compacted_messages),
        len(summary),
    )
    logging.info("Context summary:\n%s", summary)
    return CompactionResult(
        messages=compacted_messages,
        summary=summary,
        before_count=before_count,
        after_count=len(compacted_messages),
        estimated_tokens=estimated,
        after_estimated_tokens=after_estimated,
    )



def run_agent(
    question: str,
    client: OpenAI,
    model: str,
    max_steps: int = 8,
    compact_threshold: int = 4000,
    keep_recent: int = 4,
) -> str:

    """运行最小 Agent 循环，直到模型返回普通文本或达到最大步数。"""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    compaction_count = 0
    tool_call_count = 0

    for step in range(1, max_steps + 1):

        logging.info("========== Agent step %d/%d ==========", step, max_steps)

        estimated = estimate_tokens(messages)
        logging.info(
            "Context size: estimated_tokens=%d threshold=%d messages=%d",
            estimated,
            compact_threshold,
            len(messages),
        )
        if compact_threshold > 0 and estimated > compact_threshold:
            try:
                compaction = compact_messages(
                    client,
                    model,
                    messages,
                    keep_recent=keep_recent,
                )
                messages = compaction.messages
                if compaction.compacted:
                    compaction_count += 1
            except Exception as exc:
                # 压缩失败不应中断主任务，继续使用原始历史。
                logging.exception("Context compaction failed: %s", exc)


        logging.info("OpenAI request messages:\n%s", json.dumps(messages, ensure_ascii=False, indent=2))

        response = client.chat.completions.create(

            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
        )

        # 官方 SDK 返回对象，部分兼容接口则可能返回 JSON 字符串，统一转为字典。
        payload = _response_dict(response)
        logging.info(
            "OpenAI raw response:\n%s",
            json.dumps(payload, ensure_ascii=False, indent=2),
        )

        try:
            message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("接口响应缺少 choices[0].message，可能不兼容 OpenAI 格式") from exc

        messages.append(_assistant_message(message))
        tool_calls = message.get("tool_calls") or []
        logging.info(
            "Step outcome: step=%d tool_calls=%d answer_chars=%d",
            step,
            len(tool_calls),
            len(message.get("content") or ""),
        )

        if not tool_calls:
            answer = message.get("content") or ""
            logging.info(
                "Agent finished: steps=%d compactions=%d tool_calls=%d",
                step,
                compaction_count,
                tool_call_count,
            )
            return answer

        tool_call_count += len(tool_calls)
        for tool_call in tool_calls:

            name = tool_call["function"]["name"]
            arguments = tool_call["function"]["arguments"]
            logging.info("Tool call: name=%s arguments=%s", name, arguments)

            result = execute_tool(name, arguments)
            logging.info("Tool result: name=%s result=%s", name, result)

            # tool_call_id 让模型知道该结果对应哪一次工具请求。
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": result,
                }
            )




    logging.error(
        "Agent exhausted: steps=%d compactions=%d tool_calls=%d final_estimated_tokens=%d messages=%d; "
        "the model returned tool_calls in every step and never returned a final answer",
        max_steps,
        compaction_count,
        tool_call_count,
        estimate_tokens(messages),
        len(messages),
    )
    raise RuntimeError(f"Agent 在 {max_steps} 步内没有完成任务")


def configure_logging(log_file: str | None) -> None:
    """把详细过程写入 UTF-8 日志；控制台只保留最终答案或异常。"""
    if not log_file:
        logging.basicConfig(
            level=logging.CRITICAL + 1,
            handlers=[logging.NullHandler()],
            force=True,
        )
        return

    log_format = (
        "%(asctime)s | %(levelname)s | %(pathname)s:%(lineno)d "
        "| %(funcName)s() | %(message)s"
    )
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter(log_format))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    for logger_name in ("openai", "httpx", "httpcore"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    logging.info("Detailed process logging enabled: %s", os.path.abspath(log_file))


def main() -> None:

    parser = argparse.ArgumentParser(description="Minimal educational OpenAI agent")
    parser.add_argument("question", nargs="+", help="本次运行要回答的问题")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument(
        "--compact-threshold",
        type=int,
        default=4000,
        metavar="TOKENS",
        help="上下文估算超过该值时自动摘要压缩；设为 0 禁用",
    )
    parser.add_argument(
        "--keep-recent",
        type=int,
        default=4,
        metavar="MESSAGES",
        help="压缩时原样保留的最近消息数量",
    )
    parser.add_argument(
        "--log-file",
        metavar="PATH",
        help="将完整 Agent 流程和压缩对照写入指定日志文件",
    )

    args = parser.parse_args()
    configure_logging(args.log_file)

    if not os.getenv("OPENAI_API_KEY"):

        parser.error("请先设置环境变量 OPENAI_API_KEY")
    if args.max_steps < 1:
        parser.error("--max-steps 必须大于 0")
    if args.compact_threshold < 0:
        parser.error("--compact-threshold 不能小于 0")
    if args.keep_recent < 1:
        parser.error("--keep-recent 必须大于 0")

    client = OpenAI(

        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )
    try:
        answer = run_agent(
            " ".join(args.question),
            client,
            args.model,
            args.max_steps,
            compact_threshold=args.compact_threshold,
            keep_recent=args.keep_recent,
        )
    except Exception:
        logging.exception("Agent failed")
        raise

    print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    main()
