#!/usr/bin/env python3
"""一个只依赖 OpenAI SDK 的教学版 Mini Agent。

核心流程：用户问题 -> 调用 LLM -> 执行工具 -> 回填工具结果 -> 再次调用 LLM -> 最终答案。
"""

from __future__ import annotations

import argparse
import json
import logging
import os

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


def stream_message(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    on_text: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """消费 Chat Completions 流，并组装完整 assistant 消息。

    文本增量会立即交给 ``on_text``；工具调用参数则按 ``index`` 累积，
    因为一个 JSON 参数可能被模型拆成多个流式片段。
    """
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOL_SCHEMAS,
        tool_choice="auto",
        stream=True,
    )

    text_parts: list[str] = []
    partial_tool_calls: dict[int, dict[str, Any]] = {}
    chunk_number = 0

    for chunk in stream:
        chunk_number += 1
        payload = _response_dict(chunk)
        logging.debug(
            "Stream chunk #%d payload:\n%s",
            chunk_number,
            json.dumps(payload, ensure_ascii=False, indent=2),
        )

        choices = payload.get("choices") or []


        if not choices:
            logging.debug("Stream chunk #%d: no choices, skipped", chunk_number)
            continue

        choice = choices[0]
        delta = choice.get("delta") or {}
        text = delta.get("content")
        reasoning = delta.get("reasoning_content")
        if reasoning:
            logging.debug("Stream chunk #%d reasoning delta: %r", chunk_number, reasoning)
        if text:
            text_parts.append(text)
            logging.debug(
                "Stream chunk #%d text delta: %r -> text so far: %r",
                chunk_number,
                text,
                "".join(text_parts),
            )
            if on_text:
                on_text(text)


        for tool_delta in delta.get("tool_calls") or []:
            index = int(tool_delta.get("index", 0))
            call = partial_tool_calls.setdefault(
                index,
                {
                    "id": "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            if tool_delta.get("id"):
                call["id"] = tool_delta["id"]
            if tool_delta.get("type"):
                call["type"] = tool_delta["type"]

            function_delta = tool_delta.get("function") or {}
            name_part = function_delta.get("name") or ""
            arguments_part = function_delta.get("arguments") or ""
            if name_part:
                call["function"]["name"] += name_part
            if arguments_part:
                call["function"]["arguments"] += arguments_part

            logging.debug(
                "Stream chunk #%d tool delta[%d]: id=%r name_part=%r "
                "arguments_part=%r -> accumulated=%s",
                chunk_number,
                index,
                tool_delta.get("id"),
                name_part,
                arguments_part,
                json.dumps(call, ensure_ascii=False),
            )

        if choice.get("finish_reason"):

            logging.info("OpenAI stream finished: reason=%s", choice["finish_reason"])

    logging.debug(
        "Stream assembly source: text_parts=%s partial_tool_calls=%s",
        json.dumps(text_parts, ensure_ascii=False),
        json.dumps(partial_tool_calls, ensure_ascii=False),
    )
    tool_calls = [partial_tool_calls[index] for index in sorted(partial_tool_calls)]

    for index, tool_call in enumerate(tool_calls):
        if not tool_call["id"]:
            tool_call["id"] = f"tool_call_{index}"

    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts) or None,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls

    # 每轮流结束后只记录一次完整消息，便于观察文本和工具调用的最终形态。
    logging.info(
        "OpenAI stream message:\n%s",
        json.dumps(message, ensure_ascii=False, indent=2),
    )
    logging.info(
        "OpenAI stream assembled: text_chars=%d tool_calls=%d",
        len(message.get("content") or ""),
        len(tool_calls),
    )

    return message


def run_agent(
    question: str,
    client: OpenAI,
    model: str,
    max_steps: int = 8,
    on_text: Callable[[str], None] | None = None,
) -> str:

    """运行最小 Agent 循环，直到模型返回普通文本或达到最大步数。"""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for step in range(1, max_steps + 1):
        logging.info("========== Agent step %d/%d ==========", step, max_steps)
        logging.info("OpenAI request messages:\n%s", json.dumps(messages, ensure_ascii=False, indent=2))

        message = stream_message(client, model, messages, on_text=on_text)
        messages.append(_assistant_message(message))

        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            answer = message.get("content") or ""
            logging.info("Agent finished without another tool call.")
            return answer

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


    raise RuntimeError(f"Agent 在 {max_steps} 步内没有完成任务")

def configure_logging(log_file: str | None) -> None:
    """默认关闭过程日志；指定路径时将完整 DEBUG 流程写入文件。"""
    log_format = (
        "%(asctime)s | %(levelname)s | %(filename)s:%(lineno)d "
        "| %(funcName)s() | %(message)s"
    )
    if log_file:
        handler = logging.FileHandler(log_file, encoding="utf-8")
        handler.setFormatter(logging.Formatter(log_format))
        logging.basicConfig(level=logging.DEBUG, handlers=[handler], force=True)
        # 只保留本项目的 DEBUG 组装过程，屏蔽 OpenAI/httpx 的 TCP、TLS 噪声。
        for logger_name in ("openai", "httpx", "httpcore"):
            logging.getLogger(logger_name).setLevel(logging.WARNING)
        logging.info("Detailed process logging enabled: %s", log_file)

    else:
        logging.basicConfig(
            level=logging.CRITICAL + 1,
            handlers=[logging.NullHandler()],
            force=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal educational OpenAI agent")

    parser.add_argument("question", nargs="+", help="本次运行要回答的问题")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument(
        "--log-file",
        metavar="PATH",
        help="将完整 Agent 流程和每轮重组后的消息写入指定日志文件",

    )
    args = parser.parse_args()

    configure_logging(args.log_file)




    if not os.getenv("OPENAI_API_KEY"):
        parser.error("请先设置环境变量 OPENAI_API_KEY")
    if args.max_steps < 1:
        parser.error("--max-steps 必须大于 0")

    client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )

    streamed = False

    def write_text(delta: str) -> None:
        nonlocal streamed
        if not streamed:
            print("\nAssistant: ", end="", flush=True)
            streamed = True
        print(delta, end="", flush=True)

    answer = run_agent(
        " ".join(args.question),
        client,
        args.model,
        args.max_steps,
        on_text=write_text,
    )
    print() if streamed else print(f"\nAssistant: {answer}")


if __name__ == "__main__":
    main()
