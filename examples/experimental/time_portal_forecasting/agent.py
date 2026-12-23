"""One forecasting episode: the policy researches a question in a Time Portal sandbox and gives a probability.

``run`` is a Miles custom agent function. It returns the forecast and some counters as sample metadata. The outcome is
the sample's label, which Miles does not pass to the agent; ``reward.py`` does the scoring.
"""

import json
import logging
import re
import time
from typing import Any

import httpx

from examples.experimental.time_portal_forecasting.time_portal import TimePortal, TimePortalError, read_key
from miles.rollout.agentic.sandbox_reporter import report_sandbox

logger = logging.getLogger(__name__)

MAX_TURNS = 16
OUTPUT_CHARS = 6000
RESULT_CHARS = 700
# with less room than this left, the agent is told to answer
RESERVE_TOKENS = 14000
MODEL_TIMEOUT_S = 1800.0
# The crowd's odds are a ready-made answer, so the policy must not read them.
MARKET_SITES = ("polymarket", "kalshi", "manifold.markets", "metaculus", "predictit")
# Pages that list or resell those markets, often without naming them.
MARKET_MIRRORS = re.compile(
    r"prediction-?markets?|predictmarket|predictionhero|defirate\.com|octagonai|//(www\.)?prediction\.com"
    r"|coinbase\.com/[^\s]*predict|robinhood\.com/[^\s]*(event|predict)|public\.com/[^\s]*predict"
    r"|lines\.com/[^\s]*predict|coinstats\.app/[^\s]*predict|predict\.",
    re.IGNORECASE,
)
MARKET_TALK = re.compile(
    r"prediction[- ]?markets?\b|event contracts?\b|market[- ]probability|odds by site|\d\s?¢", re.IGNORECASE
)
# A market page lists Yes 96% / No 4% together with trading figures. A poll has only the percentages, and stays.
YES_NO_ODDS = re.compile(
    r"\byes\b\W{0,12}\d{1,3}(\.\d+)?\s?%\W{0,20}(\d{1,3}(\.\d+)?\s?%\W{0,9})?\bno\b|\d%\s?yes\b", re.IGNORECASE
)
TRADING = re.compile(r"\bvol(ume)?\b|\bliquidity\b|\bbettors\b|\btraders\b|\bpayout\b", re.IGNORECASE)
MARKET_PAGE_NOTICE = "[page removed: it lists betting odds on this kind of question]"
# odds usually follow the line that introduces them
LINES_AFTER_MARKET_TALK = 2
# not part of the archived web
OTHER_BLOCKED = ("cdn-cgi",)

BUDGET_NOTICE = (
    "\n\n[Your research budget is used up. Do not call more tools. Give your final answer now, "
    'ending with a line "Probability: N%".]'
)
CUT_OFF_NOTICE = (
    "Your last reply was too long and was cut off. Do not call tools. Answer now in a few sentences, "
    'ending with a line "Probability: N%".'
)


def _tool(name: str, description: str, argument: str, argument_description: str) -> dict[str, Any]:
    parameters = {
        "type": "object",
        "properties": {argument: {"type": "string", "description": argument_description}},
        "required": [argument],
    }
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


TOOLS = [
    _tool("web_search", "Search the web. Returns titles, URLs and excerpts.", "query", "What to search for."),
    _tool(
        "bash",
        "Run a bash script in your Linux machine (60 s limit, long output is cut). It has Python 3 and can read web "
        "pages, e.g. with curl -sL URL.",
        "command",
        "The script to run.",
    ),
]
_ARGUMENT = {"web_search": "query", "bash": "command"}

_PROBABILITY = re.compile(r"probability\W{0,6}(\d{1,3}(?:\.\d+)?)\s*%", re.IGNORECASE)


def parse_probability(text: str | None) -> float | None:
    """The last ``Probability: N%`` in the text as a number in [0, 1], or None."""
    found = _PROBABILITY.findall(text or "")
    if not found:
        return None
    value = float(found[-1]) / 100
    return value if value <= 1 else None


def clip(text: str, limit: int = OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters cut ...]\n{text[-half:]}"


def _mentions(text: str, words: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in words)


def _is_market_talk(text: str) -> bool:
    return _mentions(text, MARKET_SITES) or MARKET_TALK.search(text) is not None


def drop_market_lines(text: str) -> str:
    """Remove every line about prediction markets and the next two: news and poll pages quote the odds too. A text
    laid out like a market page is replaced by a notice."""
    if YES_NO_ODDS.search(text) and TRADING.search(text):
        return MARKET_PAGE_NOTICE
    kept = []
    skip = 0
    for line in text.splitlines():
        if _is_market_talk(line):
            skip = LINES_AFTER_MARKET_TALK
        elif skip:
            skip -= 1
        else:
            kept.append(line)
    return "\n".join(kept)


def format_results(results: list[dict[str, Any]]) -> str:
    blocks = []
    for result in results:
        url = result.get("url") or ""
        title = result.get("title") or "(no title)"
        if _is_market_talk(f"{url} {title}") or MARKET_MIRRORS.search(url):
            continue
        snippet = drop_market_lines(result.get("snippet") or "")
        if snippet == MARKET_PAGE_NOTICE:
            continue
        date = result.get("published_at") or "date unknown"
        text = clip(snippet, RESULT_CHARS)
        blocks.append(f"{title}\n{url} ({date})\n{text}")
    return "\n\n".join(blocks) or "No results."


async def call_tool(portal: TimePortal, call: dict[str, Any], counts: dict[str, int]) -> str:
    """Run one tool call. Every problem comes back as text, so the model can react to it."""
    function = call.get("function") or {}
    name = function.get("name")
    try:
        arguments = json.loads(function.get("arguments") or "{}")
        argument = str(arguments[_ARGUMENT[name]])
    except (KeyError, TypeError, ValueError):
        counts["bad_calls"] += 1
        return "Error: unknown tool or bad arguments."
    if name == "bash" and (_mentions(argument, MARKET_SITES + OTHER_BLOCKED) or MARKET_MIRRORS.search(argument)):
        counts["blocked"] += 1
        return "Error: this site is not available."
    try:
        if name == "web_search":
            counts["searches"] += 1
            return format_results(await portal.search(argument))
        counts["bash"] += 1
        return clip(drop_market_lines(await portal.bash(argument))) or "(no output)"
    except TimePortalError as e:
        counts["tool_errors"] += 1
        logger.warning("tool %s failed: %s", name, e)
        return "Error: the tool is temporarily unavailable."


def _model_client(api_key: str | None) -> httpx.AsyncClient:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return httpx.AsyncClient(headers=headers, timeout=MODEL_TIMEOUT_S)


async def run(
    base_url: str,
    prompt: list[dict[str, Any]],
    request_kwargs: dict[str, Any],
    metadata: dict[str, Any],
    api_key: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    started = time.monotonic()
    tool_seconds = 0.0
    counts = dict.fromkeys(("searches", "bash", "blocked", "bad_calls", "tool_errors", "cut_off"), 0)
    messages = list(prompt)
    max_seq_len = metadata["max_seq_len"]
    probability: float | None = None
    stop = "turn_limit"
    turns = 0
    sandbox_key = base_url.rsplit("/", 1)[-1]

    # A sandbox that never boots raises before the first model call, so Miles drops the sample instead of scoring it.
    async with TimePortal(metadata["as_of"]) as portal, _model_client(api_key) as model:
        boot_seconds = time.monotonic() - started
        report_sandbox(sandbox_key, task=metadata["question_id"], provider="epochal", sandbox_id=portal.sandbox_id)
        for turns in range(1, MAX_TURNS + 1):
            payload = {"model": "default", "messages": messages, "tools": TOOLS, **request_kwargs}
            response = await model.post(f"{base_url}/v1/chat/completions", json=payload)
            if response.status_code == 400:
                # --session-fit-max-seq-len refuses a prompt that leaves no room for a reply
                logger.warning("model call refused: %s", response.text[:300])
                stop = "context_full"
                break
            response.raise_for_status()
            reply = response.json()
            choice = reply["choices"][0]
            message = choice["message"]
            if choice.get("finish_reason") == "length":
                counts["cut_off"] += 1
                if counts["cut_off"] > 1:
                    stop = "reply_too_long"
                    break
                messages += [message, {"role": "user", "content": CUT_OFF_NOTICE}]
                continue
            calls = message.get("tool_calls") or []
            if not calls:
                probability = parse_probability(message.get("content"))
                stop = "answered" if probability is not None else "no_probability"
                break
            messages.append(message)
            tool_started = time.monotonic()
            for call in calls:
                output = await call_tool(portal, call, counts)
                messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": output})
            tool_seconds += time.monotonic() - tool_started
            report_sandbox(sandbox_key)
            used = reply["usage"]["total_tokens"] + OUTPUT_CHARS * len(calls)
            if turns >= MAX_TURNS - 1 or used > max_seq_len - RESERVE_TOKENS:
                messages[-1]["content"] += BUDGET_NOTICE
        report_sandbox(sandbox_key, status="finished")

    return {
        "forecast": probability,
        "forecast_stop": stop,
        "forecast_turns": turns,
        "forecast_counts": counts,
        "forecast_episode_s": round(time.monotonic() - started, 1),
        "agent_metrics": {"total_tool_time": tool_seconds + boot_seconds},
    }


async def preflight(args: Any) -> None:
    """Fail the run at startup when the key is missing or a sandbox cannot run a command at its instant."""
    read_key()
    async with TimePortal("2026-09-01T12:00:00Z") as portal:
        output = await portal.bash("date -u +%Y-%m-%d")
    if "2026-09-01" not in output:
        raise TimePortalError(f"the sandbox clock is wrong: {output!r}")
