#!/usr/bin/env python
"""agent/llm_client.py — V4 多后端纯标准库 LLM 客户端 (Anthropic/Agnes SSE 含多模态降级 + OpenAI-compatible + Mock)。"""
from __future__ import annotations

import copy
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

_LLM_PROXY_MODE: Optional[object] = None
_LLM_PROXY_LOCK = threading.Lock()


def _llm_open(req: urllib.request.Request, timeout_s: int):
    """直连优先(绕过 WSL 环境变量代理)，连接失败时自动回退系统 https_proxy。"""
    global _LLM_PROXY_MODE
    https_proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    with _LLM_PROXY_LOCK:
        mode = _LLM_PROXY_MODE
        if mode is None:
            probe_timeout = min(5, timeout_s) if https_proxy else timeout_s
            try:
                resp = direct.open(req, timeout=probe_timeout)
                _LLM_PROXY_MODE = False
                return resp
            except urllib.error.HTTPError:
                _LLM_PROXY_MODE = False
                raise
            except (urllib.error.URLError, TimeoutError, OSError):
                if not https_proxy:
                    raise
                _LLM_PROXY_MODE = https_proxy
                mode = https_proxy

    if mode is False:
        return direct.open(req, timeout=timeout_s)
    if mode:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"https": mode, "http": mode})
        )
        return opener.open(req, timeout=timeout_s)
    return direct.open(req, timeout=timeout_s)


def _has_image_blocks(messages: List[Dict[str, Any]]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for blk in content:
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "image":
                return True
            if blk.get("type") == "tool_result" and isinstance(blk.get("content"), list):
                if any(isinstance(sub, dict) and sub.get("type") == "image" for sub in blk["content"]):
                    return True
    return False


def _strip_image_blocks(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cloned = copy.deepcopy(messages)
    for msg in cloned:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        new_c = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "image":
                new_c.append({"type": "text", "text": "[已附加 head_cam 视觉截图]"})
            elif isinstance(blk, dict) and blk.get("type") == "tool_result" and isinstance(blk.get("content"), list):
                txt_parts = [
                    sub.get("text", "")
                    for sub in blk["content"]
                    if isinstance(sub, dict) and sub.get("type") == "text"
                ]
                blk["content"] = "\n".join(p for p in txt_parts if p) or "[inspect_view 已返回文字 FoV]"
                new_c.append(blk)
            else:
                new_c.append(blk)
        msg["content"] = new_c
    return cloned


class AnthropicLLMClient:
    """Anthropic Messages API 流式客户端 (兼容 Agnes 网关，支持多模态自动降级)。"""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 4096,
        timeout_s: int = 120,
        retries: int = 3,
    ):
        self.model = model or os.environ.get("AGENT_MODEL", "agnes-2.5-flash")
        self.base_url = (base_url or os.environ.get("AGNES_BASE_URL", "https://apihub.agnes-ai.com")).rstrip("/")
        self.max_tokens = int(max_tokens)
        self.timeout_s = int(timeout_s)
        self.retries = int(retries)
        self.supports_vision: bool = True

    def _headers(self) -> Dict[str, str]:
        token = (
            os.environ.get("AGNES_API_KEY", "")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
            or os.environ.get("ANTHROPIC_API_KEY", "")
        )
        if not token:
            raise RuntimeError("未检测到 AGNES_API_KEY / ANTHROPIC_AUTH_TOKEN / ANTHROPIC_API_KEY 环境变量")
        return {
            "content-type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": token,
            "authorization": f"Bearer {token}",
            "accept": "text/event-stream",
            "user-agent": "g1-home-agent/1.0",
        }

    def call(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        cur_messages = messages if self.supports_vision else _strip_image_blocks(messages)
        last_err = None
        for attempt in range(self.retries):
            payload: Dict[str, Any] = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "system": system_prompt,
                "stream": True,
                "messages": cur_messages,
            }
            if tools:
                payload["tools"] = tools

            text_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            stop_reason = None
            usage: Dict[str, Any] = {}
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/v1/messages",
                    data=json.dumps(payload).encode("utf-8"),
                    headers=self._headers(),
                    method="POST",
                )
                with _llm_open(req, self.timeout_s) as resp:
                    if resp.status != 200:
                        body = resp.read().decode("utf-8", errors="replace")[:200]
                        raise RuntimeError(f"http {resp.status}: {body}")
                    body_lines = [ln.decode("utf-8", errors="replace") for ln in resp]

                cur_tool = None
                for line in body_lines:
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        ev = json.loads(data)
                    except Exception:
                        continue
                    et = ev.get("type", "")
                    if et == "content_block_start":
                        cb = ev.get("content_block", {})
                        if cb.get("type") == "tool_use":
                            cur_tool = {"id": cb.get("id"), "name": cb.get("name"), "input": {}}
                    elif et == "content_block_delta":
                        d = ev.get("delta", {})
                        dt = d.get("type", "")
                        if dt == "text_delta":
                            text_parts.append(d.get("text", ""))
                        elif dt == "input_json_delta" and cur_tool is not None:
                            cur_tool["input_json"] = cur_tool.get("input_json", "") + d.get("partial_json", "")
                    elif et == "content_block_stop":
                        if cur_tool is not None:
                            raw = cur_tool.get("input_json", "")
                            try:
                                parsed = json.loads(raw) if raw.strip() else {}
                            except json.JSONDecodeError:
                                parsed = {"_unparsed": raw[:200]}
                            cur_tool.pop("input_json", None)
                            cur_tool["input"] = parsed
                            tool_calls.append(cur_tool)
                            cur_tool = None
                    elif et == "message_delta":
                        d = ev.get("delta", {})
                        if "stop_reason" in d:
                            stop_reason = d["stop_reason"]
                        if isinstance(ev.get("usage"), dict):
                            usage = {**usage, **ev["usage"]}
                    elif et == "message_start" and isinstance((ev.get("message") or {}).get("usage"), dict):
                        usage = {**ev["message"]["usage"], **usage}
                    elif et == "error":
                        raise RuntimeError(f"stream error: {ev}")

                result = {
                    "text": "".join(text_parts),
                    "tool_calls": tool_calls,
                    "stop_reason": stop_reason,
                    "usage": usage,
                }
                if not result["text"] and not result["tool_calls"]:
                    raise RuntimeError(f"empty content (stop={stop_reason})")
                return result
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")[:220]
                except Exception:
                    pass
                last_err = f"HTTPError {e.code}: {err_body or e.reason}"
                if e.code in (400, 422) and _has_image_blocks(cur_messages):
                    eb_low = (err_body or "").lower()
                    is_vision_unsupported = any(
                        k in eb_low
                        for k in ("vision", "multimodal", "image_url", "does not support image", "unsupported media", "content block type", "image input")
                    )
                    print(
                        f"[WARN][{type(self).__name__}] HTTP {e.code} with images (permanent_disable={is_vision_unsupported}): {last_err[:160]}",
                        file=sys.stderr,
                        flush=True,
                    )
                    if is_vision_unsupported:
                        self.supports_vision = False
                    cur_messages = _strip_image_blocks(cur_messages)
                    continue
                if attempt < self.retries - 1:
                    time.sleep(30 if e.code == 429 else 2 * (attempt + 1))
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                le_low = last_err.lower()
                if _has_image_blocks(cur_messages) and any(k in le_low for k in ("image", "vision", "multimodal", "400", "422")):
                    is_vision_unsupported = any(
                        k in le_low
                        for k in ("does not support image", "unsupported media", "content block type", "image input", "not a multimodal", "not support vision", "invalid image")
                    )
                    print(
                        f"[WARN][{type(self).__name__}] Exception with images (permanent_disable={is_vision_unsupported}): {last_err[:160]}",
                        file=sys.stderr,
                        flush=True,
                    )
                    if is_vision_unsupported:
                        self.supports_vision = False
                    cur_messages = _strip_image_blocks(cur_messages)
                    continue
                if attempt < self.retries - 1:
                    if "429" in last_err or "Too Many Requests" in last_err:
                        time.sleep(30)
                    else:
                        time.sleep(2 * (attempt + 1))

        raise RuntimeError(f"LLM 调用失败 ({self.retries} 次): {last_err}")


class OpenAILLMClient:
    """OpenAI Chat Completions 兼容客户端 (原生支持多模态 image_url + tool_calls，适配 Agnes/OpenAI/Qwen)。"""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 4096,
        timeout_s: int = 120,
        retries: int = 3,
        supports_vision: bool = True,
    ):
        self.model = model or os.environ.get("AGENT_MODEL", "agnes-2.5-flash")
        env_base = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("AGNES_BASE_URL")
            or os.environ.get("ANTHROPIC_BASE_URL")
            or ("https://apihub.agnes-ai.com" if ("agnes" in self.model.lower() or os.environ.get("AGNES_API_KEY")) else "https://api.openai.com")
        )
        self.base_url = str(env_base).rstrip("/")
        self.max_tokens = int(max_tokens)
        self.timeout_s = int(timeout_s)
        self.retries = int(retries)
        self.supports_vision: bool = bool(supports_vision)

    def _headers(self) -> Dict[str, str]:
        token = (
            os.environ.get("OPENAI_API_KEY", "")
            or os.environ.get("AGNES_API_KEY", "")
            or os.environ.get("DEEPSEEK_API_KEY", "")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
            or os.environ.get("ANTHROPIC_API_KEY", "")
        )
        if not token:
            raise RuntimeError("未检测到 OPENAI_API_KEY / AGNES_API_KEY / DEEPSEEK_API_KEY / ANTHROPIC_AUTH_TOKEN 环境变量")
        return {
            "content-type": "application/json",
            "authorization": f"Bearer {token}",
            "user-agent": "g1-home-agent/1.0",
        }

    @staticmethod
    def _image_block_to_oai(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        src = block.get("source") or {}
        if src.get("type") == "base64" and src.get("data"):
            mt = str(src.get("media_type") or "image/jpeg")
            return {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{src['data']}"}}
        if block.get("type") == "image_url":
            return block
        return None

    @staticmethod
    def _to_openai_messages(system_prompt: str, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, str):
                out.append({"role": role, "content": content})
                continue
            if role == "assistant":
                texts = [b["text"] for b in content if b.get("type") == "text"]
                tcs = [
                    {
                        "id": b["id"],
                        "type": "function",
                        "function": {
                            "name": b["name"],
                            "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False),
                        },
                    }
                    for b in content
                    if b.get("type") == "tool_use"
                ]
                entry: Dict[str, Any] = {"role": "assistant", "content": "\n".join(texts) if texts else None}
                if tcs:
                    entry["tool_calls"] = tcs
                out.append(entry)
            elif role == "user":
                tool_results = [b for b in content if b.get("type") == "tool_result"]
                if tool_results:
                    pending_images: List[Dict[str, Any]] = []
                    for tr in tool_results:
                        rc = tr.get("content", "")
                        if isinstance(rc, list):
                            txt_parts = []
                            for sub in rc:
                                if not isinstance(sub, dict):
                                    continue
                                if sub.get("type") == "text":
                                    txt_parts.append(sub.get("text", ""))
                                elif sub.get("type") in ("image", "image_url"):
                                    img_item = OpenAILLMClient._image_block_to_oai(sub)
                                    if img_item is not None:
                                        pending_images.append(img_item)
                            rc = "\n".join(txt_parts)
                        out.append({
                            "role": "tool",
                            "tool_call_id": tr["tool_use_id"],
                            "content": rc,
                        })
                    # OpenAI/Agnes 协议要求图像以独立 user 消息紧跟在 role="tool" 之后，避免网关把 base64 当纯文本分词
                    if pending_images:
                        user_parts: List[Dict[str, Any]] = [
                            {
                                "type": "text",
                                "text": (
                                    "以上为机器人第一视角 head_cam 实时拍摄的 SoM 视觉标注图"
                                    "（彩色框编号与文字检测列表对应），请结合图像完成物体确认、门/开关状态识别与下一步规划。"
                                ),
                            }
                        ]
                        user_parts.extend(pending_images)
                        out.append({"role": "user", "content": user_parts})
                else:
                    has_img = any(isinstance(b, dict) and b.get("type") in ("image", "image_url") for b in content)
                    if has_img:
                        parts: List[Dict[str, Any]] = []
                        for b in content:
                            if not isinstance(b, dict):
                                continue
                            if b.get("type") == "text":
                                parts.append({"type": "text", "text": b.get("text", "")})
                            elif b.get("type") in ("image", "image_url"):
                                img_item = OpenAILLMClient._image_block_to_oai(b)
                                if img_item is not None:
                                    parts.append(img_item)
                        out.append({"role": "user", "content": parts})
                    else:
                        texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                        out.append({"role": "user", "content": "\n".join(texts)})
        return out

    def call(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        oai_tools = (
            [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in tools]
            if tools
            else None
        )
        cur_messages = messages if self.supports_vision else _strip_image_blocks(messages)
        url = self.base_url if self.base_url.endswith("/v1") else f"{self.base_url}/v1"
        last_err = None
        for attempt in range(self.retries):
            payload: Dict[str, Any] = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "messages": self._to_openai_messages(system_prompt, cur_messages),
            }
            if oai_tools:
                payload["tools"] = oai_tools
            try:
                req = urllib.request.Request(
                    f"{url}/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers=self._headers(),
                    method="POST",
                )
                with _llm_open(req, self.timeout_s) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    if resp.status != 200:
                        raise RuntimeError(f"http {resp.status}: {raw[:220]}")
                    data = json.loads(raw)

                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                tool_calls = []
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    args_str = fn.get("arguments") or "{}"
                    try:
                        parsed = json.loads(args_str)
                    except json.JSONDecodeError:
                        parsed = {"_unparsed": args_str[:200]}
                    tool_calls.append({"id": tc.get("id"), "name": fn.get("name"), "input": parsed})
                usage = dict(data.get("usage") or {})
                pt_det = usage.get("prompt_tokens_details")
                if isinstance(pt_det, dict) and "image_tokens" in pt_det:
                    usage["image_tokens"] = int(pt_det.get("image_tokens") or 0)
                return {
                    "text": msg.get("content") or "",
                    "tool_calls": tool_calls,
                    "stop_reason": choice.get("finish_reason"),
                    "usage": usage,
                }
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")[:220]
                except Exception:
                    pass
                last_err = f"HTTPError {e.code}: {err_body or e.reason}"
                if e.code in (400, 422) and _has_image_blocks(cur_messages):
                    eb_low = (err_body or "").lower()
                    is_vision_unsupported = any(
                        k in eb_low
                        for k in ("vision", "multimodal", "image_url", "does not support image", "unsupported media", "content block type", "image input")
                    )
                    print(
                        f"[WARN][{type(self).__name__}] HTTP {e.code} with images (permanent_disable={is_vision_unsupported}): {last_err[:160]}",
                        file=sys.stderr,
                        flush=True,
                    )
                    if is_vision_unsupported:
                        self.supports_vision = False
                    cur_messages = _strip_image_blocks(cur_messages)
                    continue
                if attempt < self.retries - 1:
                    time.sleep(30 if e.code == 429 else 2 * (attempt + 1))
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                le_low = last_err.lower()
                if _has_image_blocks(cur_messages) and any(k in le_low for k in ("image", "vision", "multimodal")):
                    is_vision_unsupported = any(
                        k in le_low
                        for k in ("does not support image", "unsupported media", "content block type", "image input", "not a multimodal", "not support vision", "invalid image")
                    )
                    print(
                        f"[WARN][{type(self).__name__}] Exception with images (permanent_disable={is_vision_unsupported}): {last_err[:160]}",
                        file=sys.stderr,
                        flush=True,
                    )
                    if is_vision_unsupported:
                        self.supports_vision = False
                    cur_messages = _strip_image_blocks(cur_messages)
                    continue
                if attempt < self.retries - 1:
                    time.sleep(30 if "429" in last_err else 2 * (attempt + 1))

        raise RuntimeError(f"OpenAI LLM 调用失败 ({self.retries} 次): {last_err}")


class MockLLMClient:
    """离线确定性脚本化 Mock 客户端，用于沙盒内无网络回归测试。"""

    def __init__(self, responses: List[Dict[str, Any]], supports_vision: bool = False):
        self.model = "mock-llm"
        self.supports_vision = bool(supports_vision)
        self._queue = list(responses)
        self._idx = 0
        self.call_history: List[Dict[str, Any]] = []

    def call(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        last_u = ""
        if messages:
            lc = messages[-1].get("content")
            if isinstance(lc, str):
                last_u = lc
            elif isinstance(lc, list):
                parts = []
                for b in lc:
                    if isinstance(b, dict):
                        if b.get("type") == "text":
                            parts.append(b.get("text", ""))
                        elif b.get("type") == "tool_result":
                            rc = b.get("content", "")
                            if isinstance(rc, list):
                                rc = "\n".join(s.get("text", "") for s in rc if isinstance(s, dict))
                            parts.append(str(rc))
                last_u = "\n".join(parts)
        self.call_history.append({
            "msg_count": len(messages),
            "roles": [m.get("role") for m in messages],
            "first_user_text": str(messages[0].get("content", ""))[:400] if messages else "",
            "last_user_text": last_u,
            "has_images": _has_image_blocks(messages),
            "has_episodic_digest": any("[EPISODIC DIGEST" in json.dumps(m, ensure_ascii=False) for m in messages),
        })

        if self._idx >= len(self._queue):
            return {"text": "已完成全部操作。", "tool_calls": [], "stop_reason": "end_turn", "usage": {"input_tokens": 50, "output_tokens": 12}}
        item = self._queue[self._idx]
        self._idx += 1
        tcs = []
        for k, tc in enumerate(item.get("tool_calls") or []):
            tcs.append({
                "id": tc.get("id") or f"mock_tc_{self._idx}_{k}",
                "name": tc["name"],
                "input": tc.get("input") or {},
            })
        return {
            "text": item.get("text", ""),
            "tool_calls": tcs,
            "stop_reason": "tool_use" if tcs else "end_turn",
            "usage": item.get("usage") or {"input_tokens": 100, "output_tokens": 20},
        }


def create_llm_client(
    provider: str = "anthropic",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    mock_responses: Optional[List[Dict[str, Any]]] = None,
    supports_vision: Optional[bool] = None,
):
    if mock_responses is not None or provider == "mock":
        return MockLLMClient(mock_responses or [], supports_vision=bool(supports_vision))
    if provider == "anthropic":
        c = AnthropicLLMClient(model=model, base_url=base_url)
        if supports_vision is not None:
            c.supports_vision = bool(supports_vision)
        return c
    if provider == "openai":
        return OpenAILLMClient(
            model=model,
            base_url=base_url,
            supports_vision=(True if supports_vision is None else bool(supports_vision)),
        )
    raise ValueError(f"不支持的 provider: {provider}")
