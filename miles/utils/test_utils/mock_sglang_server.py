import asyncio
import re
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter
from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser

from miles.utils.http_utils import find_available_port
from miles.utils.misc import NodeProbeMixin
from miles.utils.processing_utils import load_tokenizer
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer


@dataclass(frozen=True)
class ProcessResultMetaInfo:
    weight_version: str | None = None
    weight_versions: list[dict[str, str | int]] | None = None
    prefill_weight_versions: list[dict[str, str | int]] | None = None
    routed_experts: str | None = None
    spec_num_correct_drafts: int | None = None
    spec_num_proposed_drafts: int | None = None
    spec_verify_ct: int | None = None
    num_retractions: int | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class ProcessResult:
    text: str
    finish_reason: str = "stop"
    cached_tokens: int = 0
    meta_info: ProcessResultMetaInfo = ProcessResultMetaInfo()


ProcessFn = Callable[[str], ProcessResult]


class MockSGLangServer:
    def __init__(
        self,
        model_name: str,
        process_fn: ProcessFn,
        host: str | None,
        port: int,
        latency: float = 0.0,
        chat_template_path: str | None = None,
    ):
        self.tokenizer = load_tokenizer(model_name, chat_template_path=chat_template_path, trust_remote_code=True)
        self.process_fn = process_fn
        self.host = host or NodeProbeMixin._get_node_ip()
        self.port = port or find_available_port(30000)
        self.latency = latency

        self.app = FastAPI()
        self._server: UvicornThreadServer | None = None

        self.request_log: list[dict] = []
        self._concurrency = Counter()

        self._setup_routes()

    @property
    def max_concurrent(self) -> int:
        return self._concurrency.max_value

    def reset_stats(self):
        self.request_log.clear()
        self._concurrency.reset()

    def start(self):
        self._server = UvicornThreadServer(self.app, host=self.host, port=self.port, bind_host="0.0.0.0")
        self._server.start()

    def stop(self):
        if self._server is not None:
            self._server.stop()

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _setup_routes(self):
        @self.app.post("/generate")
        async def generate(request: Request):
            return await self._handle_generate_like_request(request, self._compute_generate_response)

        @self.app.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            return await self._handle_generate_like_request(request, self._compute_chat_completions_response)

        @self.app.get("/health")
        async def health():
            return JSONResponse(content={"status": "ok"})

        @self.app.post("/abort_request")
        async def abort_request(_request: Request):
            return JSONResponse(content={"status": "ok"})

    async def _handle_generate_like_request(self, request: Request, compute_fn: Callable[[dict], dict]):
        payload = await request.json()
        self.request_log.append(payload)
        with self._concurrency.track():
            if self.latency > 0:
                await asyncio.sleep(self.latency)
            response = compute_fn(payload)
        return JSONResponse(content=response)

    def _compute_generate_response(self, payload: dict) -> dict:
        return_logprob = payload.get("return_logprob", True)
        input_ids = payload.get("input_ids", [])

        prompt_str = self.tokenizer.decode(input_ids, skip_special_tokens=False)
        process_result = self.process_fn(prompt_str)
        output_ids = self.tokenizer.encode(process_result.text, add_special_tokens=False)

        prompt_tokens = len(input_ids)
        completion_tokens = len(output_ids)

        finish_reason_dict = {"type": process_result.finish_reason}
        if process_result.finish_reason == "length":
            finish_reason_dict["length"] = completion_tokens

        output_token_logprobs = [(-1 / 128 * i, token_id) for i, token_id in enumerate(output_ids)]

        meta_info = {
            "finish_reason": finish_reason_dict,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": process_result.cached_tokens,
            "completion_tokens": completion_tokens,
            **process_result.meta_info.to_dict(),
        }
        response = {"text": process_result.text, "meta_info": meta_info}
        if return_logprob:
            meta_info["output_token_logprobs"] = output_token_logprobs
        else:
            # SGLang always returns output_ids; the mock adds them only when they are the sole token source.
            response["output_ids"] = output_ids
        if payload.get("return_prompt_token_ids"):
            # The mock expands nothing, so the prompt comes back as sent.
            response["prompt_token_ids"] = list(input_ids)
        return response

    def _compute_chat_completions_response(self, payload: dict) -> dict:
        messages = payload.get("messages", [])
        tools = payload.get("tools")

        prompt_str = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, tools=tools
        )

        prompt_ids = None
        if payload.get("return_prompt_token_ids"):
            input_ids = payload.get("input_ids")
            if input_ids is not None:
                prompt_ids = list(input_ids)
            else:
                prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)

        process_result = self.process_fn(prompt_str)
        output_ids = self.tokenizer.encode(process_result.text, add_special_tokens=False)

        logprobs_content = [
            {
                "token": self.tokenizer.convert_ids_to_tokens(tid),
                "token_id": tid,
                "logprob": -1 / 128 * i,
            }
            for i, tid in enumerate(output_ids)
        ]

        finish_reason = process_result.finish_reason
        tool_calls = None
        # Like SGLang, tool_choice "none" leaves a tool call in content unparsed.
        if tools and payload.get("tool_choice") != "none" and finish_reason == "stop":
            parser = FunctionCallParser(
                tools=TypeAdapter(list[Tool]).validate_python(tools),
                tool_call_parser="qwen",
            )
            message_content, parsed_calls = parser.parse_non_stream(process_result.text)
            if parsed_calls:
                finish_reason = "tool_calls"
                # Mirror SGLang's non-streaming wire shape: ToolCall always
                # serializes ``index`` (the tool's position in the tools list,
                # via ToolCallItem.tool_index; -1 when unknown).
                tool_calls = [
                    {
                        "id": f"call{i:05d}",
                        "index": call.tool_index,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.parameters or "{}"},
                    }
                    for i, call in enumerate(parsed_calls)
                ]
        else:
            message_content = process_result.text

        output_token_logprobs = [(-1 / 128 * i, tid) for i, tid in enumerate(output_ids)]

        choice = {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": message_content,
                "tool_calls": tool_calls,
            },
            "logprobs": {"content": logprobs_content},
            "finish_reason": finish_reason,
            "meta_info": {
                "output_token_logprobs": output_token_logprobs,
                "completion_tokens": len(output_ids),
                **process_result.meta_info.to_dict(),
            },
        }
        if prompt_ids is not None:
            choice["prompt_token_ids"] = prompt_ids
        if payload.get("routed_experts_session_key") is not None:
            # An engine that held and forced every token the turn builds on; tests inject its refusals.
            held = payload["routed_experts_start_len"]
            forcing = dict(held_tokens=held, forced_tokens=held, unforced_tokens=0, retract_snapshots=0)
            choice["meta_info"]["routed_experts_forcing"] = forcing

        # Real SGLang chat responses always carry ``usage``; clients that
        # validate the full ChatCompletionResponse schema require it.
        if payload.get("input_ids") is not None:
            prompt_token_count = len(payload["input_ids"])
        else:
            prompt_token_count = len(self.tokenizer.encode(prompt_str, add_special_tokens=False))
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "mock-model",
            "choices": [choice],
            "usage": {
                "prompt_tokens": prompt_token_count,
                "completion_tokens": len(output_ids),
                "total_tokens": prompt_token_count + len(output_ids),
            },
        }


class Counter:
    def __init__(self):
        self._current = 0
        self._max = 0

    @property
    def max_value(self) -> int:
        return self._max

    def reset(self):
        self._current = 0
        self._max = 0

    @contextmanager
    def track(self):
        self._current += 1
        self._max = max(self._max, self._current)
        try:
            yield
        finally:
            self._current -= 1


def default_process_fn(prompt: str) -> ProcessResult:
    match = re.search(r"What is 1\+(\d+)\?", prompt)
    if match:
        num = int(match.group(1))
        ans = 1 + num
        return ProcessResult(text=f"\\boxed{{{ans}}}", finish_reason="stop")
    return ProcessResult(text="I don't understand.", finish_reason="stop")


@contextmanager
def with_mock_server(
    model_name: str = "Qwen/Qwen3-0.6B",
    process_fn: ProcessFn = default_process_fn,
    host: str | None = None,
    port: int | None = None,
    latency: float = 0.0,
):
    server = MockSGLangServer(
        model_name=model_name,
        process_fn=process_fn,
        host=host,
        port=port,
        latency=latency,
    )
    try:
        server.start()
        yield server
    finally:
        server.stop()
