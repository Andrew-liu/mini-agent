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


def run_agent(
    question: str,
    client: OpenAI,
    model: str,
    max_steps: int = 8,
    messages: list[dict[str, Any]] | None = None,
) -> str:
    """完成一个用户轮次；传入同一个 messages 即可保留多轮对话历史。"""
    if messages is None:
        messages = []
    if not messages:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})

    messages.append({"role": "user", "content": question})
    logging.info(
        "User turn started: question=%s history_messages=%d",
        question,
        len(messages),
    )

    for step in range(1, max_steps + 1):

        logging.info("========== Agent step %d/%d ==========", step, max_steps)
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

        if not tool_calls:
            answer = message.get("content") or ""
            logging.info(
                "User turn finished: answer=%s history_messages=%d",
                answer,
                len(messages),
            )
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
    """将完整执行过程写入 UTF-8 日志；未指定文件时关闭过程日志。"""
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
    handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter(log_format))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)

    # 屏蔽依赖库的网络调试噪声，只保留 Agent 执行过程。
    for logger_name in ("openai", "httpx", "httpcore"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    logging.info("Process logging enabled: %s", os.path.abspath(log_file))


def interactive_loop(client: OpenAI, model: str, max_steps: int) -> None:
    """复用同一个 messages 列表进行进程内多轮对话。"""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    logging.info("Interactive session started")
    print("多轮对话模式：输入 /reset 清空历史，输入 quit 或 exit 退出。")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            logging.info("Interactive session ended by user")
            print("\nBye")
            return

        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            logging.info("Interactive session ended by command")
            print("Bye")
            return
        if question.lower() == "/reset":
            messages[:] = [{"role": "system", "content": SYSTEM_PROMPT}]
            logging.info("Conversation history reset")
            print("Assistant: 对话历史已清空。")
            continue

        history_length = len(messages)
        try:
            answer = run_agent(
                question,
                client,
                model,
                max_steps,
                messages=messages,
            )
        except KeyboardInterrupt:
            del messages[history_length:]
            logging.info("Interactive session interrupted; current turn was rolled back")
            print("\nBye")
            return
        except Exception as exc:
            # 失败轮次可能留下未配对的工具消息，回滚后才能安全继续对话。
            del messages[history_length:]
            logging.exception("User turn failed and was rolled back")
            print(f"Assistant error: {exc}")
            continue

        print(f"Assistant: {answer}")



def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal educational OpenAI agent")
    parser.add_argument(
        "question",
        nargs="*",
        help="单次运行要回答的问题；省略时进入多轮对话模式",
    )
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument(
        "--log-file",
        metavar="PATH",
        help="将完整 Agent 执行过程追加写入指定日志文件",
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

    if not args.question:
        interactive_loop(client, args.model, args.max_steps)
        return

    try:
        answer = run_agent(" ".join(args.question), client, args.model, args.max_steps)
    except Exception:
        logging.exception("Agent failed")
        raise
    print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    main()
