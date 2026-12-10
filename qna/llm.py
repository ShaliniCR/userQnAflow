"""Thin wrapper around the Anthropic SDK: one place for model calls, usage accounting and errors.

Every call names its `purpose` (planner, answer, summary, conversational) so traces and the
dashboard can show which model handled which step and what it cost in tokens.
"""
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import anthropic

from .config import config

logger = logging.getLogger(__name__)

# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5", "claude-fable-5-1", "claude-fable-5-2"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    """A model call failed after the SDK's retries. `user_message` is safe to show in the chat."""

    def __init__(self, user_message: str, detail: str = ""):
        super().__init__(detail or user_message)
        self.user_message = user_message


@dataclass
class LLMResult:
    text: str
    model: str
    stop_reason: str
    usage: Dict[str, int] = field(default_factory=dict)
    data: Optional[Dict[str, Any]] = None

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"

    @property
    def truncated(self) -> bool:
        return self.stop_reason == "max_tokens"


class ClaudeLLM:
    def __init__(self) -> None:
        self._client: Optional[anthropic.Anthropic] = None

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            kwargs: Dict[str, Any] = {"max_retries": 3, "timeout": 120}
            if config.ANTHROPIC_API_KEY:
                kwargs["api_key"] = config.ANTHROPIC_API_KEY
            self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def complete(
        self,
        *,
        purpose: str,
        model: str,
        system: str,
        prompt: str,
        max_tokens: int,
        effort: str = "low",
        schema: Optional[Dict[str, Any]] = None,
    ) -> LLMResult:
        output_config: Dict[str, Any] = {"effort": effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        params: Dict[str, Any] = dict(
            model=model,
            max_tokens=max_tokens,
            # The system prompt is identical on every call for a purpose, so mark it cacheable.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
        )
        try:
            if config.REFUSAL_FALLBACKS and schema is None and model in _FALLBACK_MODELS:
                msg = self.client.beta.messages.create(betas=[_FALLBACK_BETA], fallbacks="default", **params)
            else:
                msg = self.client.messages.create(**params)
        except anthropic.AuthenticationError as e:
            raise LLMError("The answer service is not configured (invalid Anthropic credentials).", str(e))
        except anthropic.RateLimitError as e:
            raise LLMError("The answer service is busy right now. Please try again in a minute.", str(e))
        except anthropic.BadRequestError as e:
            raise LLMError("The answer service rejected the request.", str(e))
        except anthropic.APIStatusError as e:
            raise LLMError("The answer service returned an error. Please try again.", f"{e.status_code}: {e}")
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the answer service. Check the network and try again.", str(e))

        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
        u = msg.usage
        usage = {
            "input_tokens": int(getattr(u, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(u, "output_tokens", 0) or 0),
            "cache_read_tokens": int(getattr(u, "cache_read_input_tokens", 0) or 0),
            "cache_write_tokens": int(getattr(u, "cache_creation_input_tokens", 0) or 0),
        }
        result = LLMResult(text=text, model=getattr(msg, "model", model), stop_reason=msg.stop_reason or "", usage=usage)
        if schema is not None and not result.refused and text:
            try:
                result.data = json.loads(text)
            except json.JSONDecodeError:
                logger.warning("%s returned invalid JSON (stop_reason=%s)", purpose, msg.stop_reason)
        logger.info("llm %s model=%s stop=%s usage=%s", purpose, result.model, result.stop_reason, usage)
        return result


_llm: Optional[ClaudeLLM] = None


def get_llm():
    """The process-wide model client. Tests replace it with a scripted fake."""
    global _llm
    if _llm is None:
        _llm = ClaudeLLM()
    return _llm


def set_llm(llm) -> None:
    global _llm
    _llm = llm
