"""
llm_client.py
-------------
Thin, swappable wrapper around LLM provider APIs.

Design principles
~~~~~~~~~~~~~~~~~
- One public class (LLMClient) with one method (complete).
- Provider selection and credentials come from environment variables only —
  never hardcoded.
- Exponential backoff with jitter on transient failures (rate-limit, timeout,
  server error).
- Deterministic by default: temperature=0, seed fixed where supported.
- Easy to swap provider: subclass BaseLLMProvider and register it.

Supported providers (selected via LLM_PROVIDER env var):
  bedrock   → Amazon Bedrock Runtime (default)
  openai    → OpenAI Chat Completions API
  anthropic → Anthropic Messages API
  gemini    → Google Generative AI API

Required environment variables depend on the provider:
  bedrock:   AWS credentials via ~/.aws/credentials or env vars (AWS_ACCESS_KEY_ID etc.)
             optionally BEDROCK_MODEL (default: apac.anthropic.claude-3-5-sonnet-20241022-v2:0)
             optionally BEDROCK_REGION (default: ap-south-1)
  openai:    OPENAI_API_KEY, optionally OPENAI_MODEL (default: gpt-4o)
  anthropic: ANTHROPIC_API_KEY, optionally ANTHROPIC_MODEL
  gemini:    GEMINI_API_KEY, optionally GEMINI_MODEL
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_PROVIDER = "bedrock"
_DEFAULT_BEDROCK_MODEL  = "apac.anthropic.claude-3-5-sonnet-20241022-v2:0"
_DEFAULT_BEDROCK_REGION = "ap-south-1"
_DEFAULT_OPENAI_MODEL = "gpt-4o"
_DEFAULT_ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"
_DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"

_MAX_RETRIES = 4
_BASE_DELAY_S = 5.0
_MAX_DELAY_S = 60.0
_DEFAULT_MAX_TOKENS = 512
_DEFAULT_TEMPERATURE = 0.0


# ---------------------------------------------------------------------------
# LLM response container
# ---------------------------------------------------------------------------

class LLMResponse:
    """Container for a completed LLM response.

    Attributes:
        content:       Raw text returned by the model.
        model:         Model identifier used for the call.
        input_tokens:  Approximate input token count (may be 0 if unavailable).
        output_tokens: Approximate output token count.
        latency_ms:    Wall-clock latency in milliseconds.
    """

    __slots__ = ("content", "model", "input_tokens", "output_tokens", "latency_ms")

    def __init__(
        self,
        content: str,
        model: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        self.content = content
        self.model = model
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.latency_ms = latency_ms

    def __repr__(self) -> str:
        preview = self.content[:80].replace("\n", " ")
        return (
            f"LLMResponse(model={self.model!r}, "
            f"tokens={self.input_tokens}+{self.output_tokens}, "
            f"latency={self.latency_ms:.0f}ms, "
            f"content={preview!r})"
        )


# ---------------------------------------------------------------------------
# Provider base class
# ---------------------------------------------------------------------------

class BaseLLMProvider(ABC):
    """Abstract provider — one method to implement."""

    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        """Send a request and return a response.

        Args:
            system_prompt: System / instruction message.
            user_prompt:   User / context message.
            max_tokens:    Maximum tokens to generate.
            temperature:   Sampling temperature (0 = deterministic).

        Returns:
            :class:`LLMResponse` with raw text content.

        Raises:
            LLMProviderError: On non-retryable failures.
            LLMRateLimitError: On rate-limit responses (triggers retry).
            LLMTimeoutError: On timeout (triggers retry).
        """


class LLMProviderError(Exception):
    """Non-retryable provider error."""


class LLMRateLimitError(LLMProviderError):
    """Rate-limit hit — caller should back off and retry."""


class LLMTimeoutError(LLMProviderError):
    """Request timed out — caller may retry."""


# ---------------------------------------------------------------------------
# Amazon Bedrock provider
# ---------------------------------------------------------------------------

class BedrockProvider(BaseLLMProvider):
    """Amazon Bedrock Runtime provider.

    Supports Claude models (via Anthropic Messages API format) and
    Amazon Nova models (via Converse API format) automatically detected
    from the model ID.

    Uses boto3 with credentials from the standard AWS credential chain
    (~/.aws/credentials, environment variables, IAM role, etc.).

    Args:
        model_id: Bedrock model ID or inference profile ID.
        region:   AWS region for the Bedrock Runtime endpoint.
    """

    def __init__(self, model_id: str, region: str) -> None:
        self._model_id = model_id
        self._region = region

    def _is_claude(self) -> bool:
        return "anthropic" in self._model_id.lower() or "claude" in self._model_id.lower()

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        try:
            import boto3  # type: ignore
            from botocore.exceptions import ClientError  # type: ignore
        except ImportError as exc:
            raise LLMProviderError(
                "boto3 not installed. Run: pip install boto3"
            ) from exc

        client = boto3.client("bedrock-runtime", region_name=self._region)
        t0 = time.perf_counter()

        try:
            if self._is_claude():
                response = self._invoke_claude(client, system_prompt, user_prompt, max_tokens, temperature)
            else:
                response = self._invoke_converse(client, system_prompt, user_prompt, max_tokens, temperature)
        except Exception as exc:
            from botocore.exceptions import ClientError  # type: ignore
            exc_str = str(exc)
            if isinstance(exc, ClientError):
                code = exc.response["Error"]["Code"]
                if code in ("ThrottlingException", "TooManyRequestsException", "ServiceUnavailableException"):
                    raise LLMRateLimitError(exc_str) from exc
                if code in ("ModelTimeoutException", "RequestTimeout"):
                    raise LLMTimeoutError(exc_str) from exc
            raise LLMProviderError(exc_str) from exc

        latency = (time.perf_counter() - t0) * 1000
        return LLMResponse(
            content=response["content"],
            model=self._model_id,
            input_tokens=response["input_tokens"],
            output_tokens=response["output_tokens"],
            latency_ms=latency,
        )

    def _invoke_claude(
        self,
        client,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> dict:
        """Invoke a Claude model using the Anthropic Messages API body format."""
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        })
        resp = client.invoke_model(
            modelId=self._model_id,
            body=body,
            contentType="application/json",
            accept="application/json",
        )
        data = json.loads(resp["body"].read())
        content = data["content"][0]["text"] if data.get("content") else ""
        usage = data.get("usage", {})
        return {
            "content": content,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }

    def _invoke_converse(
        self,
        client,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> dict:
        """Invoke any model using the Bedrock Converse API (Nova, Titan, etc.)."""
        resp = client.converse(
            modelId=self._model_id,
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": [{"text": user_prompt}]}],
            inferenceConfig={
                "maxTokens": max_tokens,
                "temperature": temperature,
            },
        )
        content = resp["output"]["message"]["content"][0]["text"]
        usage = resp.get("usage", {})
        return {
            "content": content,
            "input_tokens": usage.get("inputTokens", 0),
            "output_tokens": usage.get("outputTokens", 0),
        }


# ---------------------------------------------------------------------------
# OpenAI provider
# ---------------------------------------------------------------------------

class OpenAIProvider(BaseLLMProvider):
    """OpenAI Chat Completions provider."""

    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key
        self._model = model

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        try:
            import openai  # type: ignore
        except ImportError as exc:
            raise LLMProviderError(
                "openai package not installed. Run: pip install openai"
            ) from exc

        client = openai.OpenAI(api_key=self._api_key)
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                response_format={"type": "json_object"},
                seed=42,
            )
        except Exception as exc:
            cls_name = type(exc).__name__.lower()
            if "ratelimit" in cls_name or "429" in str(exc):
                raise LLMRateLimitError(str(exc)) from exc
            if "timeout" in cls_name:
                raise LLMTimeoutError(str(exc)) from exc
            raise LLMProviderError(str(exc)) from exc

        latency = (time.perf_counter() - t0) * 1000
        choice = resp.choices[0]
        usage  = resp.usage or type("U", (), {"prompt_tokens": 0, "completion_tokens": 0})()
        return LLMResponse(
            content=choice.message.content or "",
            model=resp.model,
            input_tokens=getattr(usage, "prompt_tokens", 0),
            output_tokens=getattr(usage, "completion_tokens", 0),
            latency_ms=latency,
        )


# ---------------------------------------------------------------------------
# Anthropic provider
# ---------------------------------------------------------------------------

class AnthropicProvider(BaseLLMProvider):
    """Anthropic Messages API provider."""

    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key
        self._model = model

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        try:
            import anthropic  # type: ignore
        except ImportError as exc:
            raise LLMProviderError(
                "anthropic package not installed. Run: pip install anthropic"
            ) from exc

        client = anthropic.Anthropic(api_key=self._api_key)
        t0 = time.perf_counter()
        try:
            resp = client.messages.create(
                model=self._model,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception as exc:
            cls_name = type(exc).__name__.lower()
            if "ratelimit" in cls_name or "429" in str(exc):
                raise LLMRateLimitError(str(exc)) from exc
            if "timeout" in cls_name:
                raise LLMTimeoutError(str(exc)) from exc
            raise LLMProviderError(str(exc)) from exc

        latency = (time.perf_counter() - t0) * 1000
        content = resp.content[0].text if resp.content else ""
        return LLMResponse(
            content=content,
            model=self._model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=latency,
        )


# ---------------------------------------------------------------------------
# Gemini provider
# ---------------------------------------------------------------------------

class GeminiProvider(BaseLLMProvider):
    """Google Generative AI provider (uses google-genai SDK)."""

    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key
        self._model = model

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        try:
            import google.genai as genai  # type: ignore
            from google.genai import types as genai_types  # type: ignore
        except ImportError as exc:
            raise LLMProviderError(
                "google-genai not installed. Run: pip install google-genai"
            ) from exc

        client = genai.Client(api_key=self._api_key)
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                    response_mime_type="application/json",
                ),
            )
        except Exception as exc:
            exc_str = str(exc)
            cls_name = type(exc).__name__.lower()
            if "429" in exc_str or "resource_exhausted" in exc_str.lower() or "quota" in cls_name:
                raise LLMRateLimitError(exc_str) from exc
            if "timeout" in cls_name or "deadline" in exc_str.lower():
                raise LLMTimeoutError(exc_str) from exc
            raise LLMProviderError(exc_str) from exc

        latency = (time.perf_counter() - t0) * 1000
        content = resp.text if resp.text else ""
        usage = resp.usage_metadata
        return LLMResponse(
            content=content,
            model=self._model,
            input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
            latency_ms=latency,
        )


# ---------------------------------------------------------------------------
# LLMClient — public interface with retry logic
# ---------------------------------------------------------------------------

class LLMClient:
    """Retry-capable wrapper around any :class:`BaseLLMProvider`.

    Instantiate once and call :meth:`complete` per message.

    Args:
        provider:     Override auto-detection from environment.
        max_retries:  Maximum retry attempts on transient errors.
        max_tokens:   Maximum tokens to generate per call.
        temperature:  Sampling temperature.

    Environment variables:
        LLM_PROVIDER       One of ``bedrock``, ``openai``, ``anthropic``, ``gemini``.
        BEDROCK_MODEL      Optional model/profile ID override.
        BEDROCK_REGION     Optional AWS region override (default: ap-south-1).
        OPENAI_API_KEY     Required when provider == openai.
        OPENAI_MODEL       Optional model override.
        ANTHROPIC_API_KEY  Required when provider == anthropic.
        ANTHROPIC_MODEL    Optional model override.
        GEMINI_API_KEY     Required when provider == gemini.
        GEMINI_MODEL       Optional model override.
    """

    def __init__(
        self,
        provider: Optional[BaseLLMProvider] = None,
        max_retries: int = _MAX_RETRIES,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        temperature: float = _DEFAULT_TEMPERATURE,
    ) -> None:
        self._provider = provider or self._build_provider()
        self._max_retries = max_retries
        self._max_tokens = max_tokens
        self._temperature = temperature

    @staticmethod
    def _build_provider() -> BaseLLMProvider:
        """Auto-detect provider and credentials from environment."""
        name = os.getenv("LLM_PROVIDER", _DEFAULT_PROVIDER).lower().strip()

        if name == "bedrock":
            model  = os.getenv("BEDROCK_MODEL",  _DEFAULT_BEDROCK_MODEL)
            region = os.getenv("BEDROCK_REGION", _DEFAULT_BEDROCK_REGION)
            logger.info("LLM provider: Amazon Bedrock / %s (region=%s)", model, region)
            return BedrockProvider(model_id=model, region=region)

        if name == "openai":
            key = os.getenv("OPENAI_API_KEY", "")
            if not key:
                raise LLMProviderError(
                    "OPENAI_API_KEY environment variable is not set."
                )
            model = os.getenv("OPENAI_MODEL", _DEFAULT_OPENAI_MODEL)
            logger.info("LLM provider: OpenAI / %s", model)
            return OpenAIProvider(api_key=key, model=model)

        if name == "anthropic":
            key = os.getenv("ANTHROPIC_API_KEY", "")
            if not key:
                raise LLMProviderError(
                    "ANTHROPIC_API_KEY environment variable is not set."
                )
            model = os.getenv("ANTHROPIC_MODEL", _DEFAULT_ANTHROPIC_MODEL)
            logger.info("LLM provider: Anthropic / %s", model)
            return AnthropicProvider(api_key=key, model=model)

        if name == "gemini":
            key = os.getenv("GEMINI_API_KEY", "")
            if not key:
                raise LLMProviderError(
                    "GEMINI_API_KEY environment variable is not set."
                )
            model = os.getenv("GEMINI_MODEL", _DEFAULT_GEMINI_MODEL)
            logger.info("LLM provider: Gemini / %s", model)
            return GeminiProvider(api_key=key, model=model)

        raise LLMProviderError(
            f"Unknown LLM_PROVIDER={name!r}. "
            "Supported: bedrock, openai, anthropic, gemini."
        )

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        """Send a prompt and return a response, retrying on transient errors.

        Args:
            system_prompt: Instruction / persona prompt.
            user_prompt:   Context and task prompt.
            max_tokens:    Override instance default.
            temperature:   Override instance default.

        Returns:
            :class:`LLMResponse`.

        Raises:
            LLMProviderError: After all retries are exhausted.
        """
        mt   = max_tokens  if max_tokens  is not None else self._max_tokens
        temp = temperature if temperature is not None else self._temperature

        last_exc: Optional[Exception] = None
        for attempt in range(1, self._max_retries + 1):
            try:
                resp = self._provider.complete(
                    system_prompt, user_prompt, mt, temp
                )
                logger.debug(
                    "LLM call succeeded on attempt %d: %s", attempt, resp
                )
                return resp
            except (LLMRateLimitError, LLMTimeoutError) as exc:
                last_exc = exc
                delay = min(
                    _BASE_DELAY_S * (2 ** (attempt - 1)) + random.uniform(0, 2),
                    _MAX_DELAY_S,
                )
                logger.warning(
                    "LLM transient error on attempt %d/%d (%s). "
                    "Retrying in %.1fs.",
                    attempt, self._max_retries, type(exc).__name__, delay,
                )
                time.sleep(delay)
            except LLMProviderError:
                raise
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Unexpected LLM error on attempt %d/%d: %s",
                    attempt, self._max_retries, exc,
                )

        raise LLMProviderError(
            f"LLM failed after {self._max_retries} attempts. "
            f"Last error: {last_exc}"
        )
