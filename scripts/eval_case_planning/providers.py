from __future__ import annotations

import abc
import json
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from typing import Callable

from .json_utils import extract_json_value


class ProviderExecutionError(RuntimeError):
    """Raised when provider output cannot be obtained."""


DEFAULT_CODEX_REASONING_EFFORT = "high"
ALLOWED_CODEX_REASONING_EFFORTS = {"none", "low", "medium", "high", "xhigh"}


def _codex_reasoning_effort() -> str:
    value = os.environ.get(
        "NOHARM_CODEX_REASONING_EFFORT",
        DEFAULT_CODEX_REASONING_EFFORT,
    ).strip().lower()
    if value in ALLOWED_CODEX_REASONING_EFFORTS:
        return value
    return DEFAULT_CODEX_REASONING_EFFORT


def _schema_allows_null(schema: Any) -> bool:
    if not isinstance(schema, dict):
        return False
    schema_type = schema.get("type")
    if schema_type == "null":
        return True
    if isinstance(schema_type, list) and "null" in schema_type:
        return True
    any_of = schema.get("anyOf")
    if isinstance(any_of, list):
        for branch in any_of:
            if isinstance(branch, dict) and branch.get("type") == "null":
                return True
    return False


def _with_nullable_wrapper(schema: Any) -> dict[str, Any]:
    if _schema_allows_null(schema):
        if isinstance(schema, dict):
            return schema
        return {"anyOf": [{"const": schema}, {"type": "null"}]}
    if isinstance(schema, dict):
        if "enum" in schema:
            return {"anyOf": [schema, {"type": "null"}]}
        schema_type = schema.get("type")
        if isinstance(schema_type, str) and schema_type != "null":
            out = dict(schema)
            out["type"] = [schema_type, "null"]
            return out
        if isinstance(schema_type, list):
            out = dict(schema)
            if "null" not in out["type"]:
                out["type"] = list(out["type"]) + ["null"]
            return out
    return {"anyOf": [schema, {"type": "null"}]}


def build_codex_compatible_output_schema(schema: Any) -> Any:
    """Transform schema to satisfy Codex response-format object-required constraints."""
    if isinstance(schema, list):
        return [build_codex_compatible_output_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema

    out: dict[str, Any] = {}
    for key, value in schema.items():
        out[key] = build_codex_compatible_output_schema(value)

    properties = out.get("properties")
    if out.get("type") == "object" and isinstance(properties, dict):
        required = out.get("required")
        original_required = (
            set(required)
            if isinstance(required, list)
            else set()
        )
        for prop_name, prop_schema in list(properties.items()):
            if prop_name not in original_required:
                properties[prop_name] = _with_nullable_wrapper(prop_schema)
        out["required"] = list(properties.keys())

    return out


@dataclass
class ProviderResult:
    raw_text: str
    parsed_json: Any | None
    stderr: str
    exit_code: int
    latency_ms: int
    provider: str
    model: str | None
    command: list[str]
    schema_enforced: bool
    schema_enforcement_error: str


class ProviderAdapter(abc.ABC):
    name: str

    @abc.abstractmethod
    def build_command(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        cwd: Path,
        output_path: Path | None = None,
    ) -> list[str]:
        raise NotImplementedError

    @abc.abstractmethod
    def run(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        timeout_sec: int,
        cwd: Path,
    ) -> ProviderResult:
        raise NotImplementedError


class CodexCliAdapter(ProviderAdapter):
    name = "codex"

    def __init__(self, binary: str = "codex") -> None:
        self.binary = binary

    def build_command(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        cwd: Path,
        output_path: Path | None = None,
    ) -> list[str]:
        return self._build_command(
            prompt=prompt,
            schema_path=schema_path,
            model=model,
            cwd=cwd,
            output_path=output_path,
            include_schema=True,
        )

    def _build_command(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        cwd: Path,
        output_path: Path | None,
        *,
        include_schema: bool,
    ) -> list[str]:
        if output_path is None:
            raise ValueError("Codex adapter requires output_path for --output-last-message")
        command = [
            self.binary,
            "exec",
            "--skip-git-repo-check",
            "--config",
            f'model_reasoning_effort="{_codex_reasoning_effort()}"',
            "--output-last-message",
            str(output_path),
            "--cd",
            str(cwd),
        ]
        if include_schema:
            command.extend(["--output-schema", str(schema_path)])
        if model:
            command.extend(["--model", model])
        command.append("-")
        return command

    def _run_once(self, *, command: list[str], prompt: str, timeout_sec: int) -> tuple[str, subprocess.CompletedProcess[str], int]:
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ProviderExecutionError(
                f"Codex provider timed out after {timeout_sec}s."
            ) from exc
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return completed.stdout.strip(), completed, elapsed_ms

    def run(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        timeout_sec: int,
        cwd: Path,
    ) -> ProviderResult:
        with tempfile.NamedTemporaryFile(prefix="codex-last-message-", suffix=".txt", delete=False) as handle:
            output_path = Path(handle.name)
        with tempfile.NamedTemporaryFile(prefix="codex-output-schema-", suffix=".json", delete=False) as schema_handle:
            codex_schema_path = Path(schema_handle.name)
            original_schema = json.loads(schema_path.read_text(encoding="utf-8"))
            codex_schema = build_codex_compatible_output_schema(original_schema)
            codex_schema_path.write_text(
                json.dumps(codex_schema, ensure_ascii=True),
                encoding="utf-8",
            )

        command = self._build_command(
            prompt=prompt,
            schema_path=codex_schema_path,
            model=model,
            cwd=cwd,
            output_path=output_path,
            include_schema=True,
        )
        _, completed, elapsed_ms = self._run_once(command=command, prompt=prompt, timeout_sec=timeout_sec)
        raw_text = output_path.read_text(encoding="utf-8").strip() if output_path.exists() else ""

        try:
            if (
                completed.returncode != 0
                and "invalid_json_schema" in completed.stderr
            ):
                schema_enforcement_error = completed.stderr.strip()
                fallback_command = self._build_command(
                    prompt=prompt,
                    schema_path=codex_schema_path,
                    model=model,
                    cwd=cwd,
                    output_path=output_path,
                    include_schema=False,
                )
                _, fallback_completed, fallback_elapsed_ms = self._run_once(
                    command=fallback_command, prompt=prompt, timeout_sec=timeout_sec
                )
                fallback_raw_text = output_path.read_text(encoding="utf-8").strip() if output_path.exists() else ""
                if fallback_raw_text:
                    raw_text = fallback_raw_text
                else:
                    raw_text = fallback_completed.stdout.strip()
                return ProviderResult(
                    raw_text=raw_text,
                    parsed_json=extract_json_value(raw_text),
                    stderr=fallback_completed.stderr.strip(),
                    exit_code=fallback_completed.returncode,
                    latency_ms=elapsed_ms + fallback_elapsed_ms,
                    provider=self.name,
                    model=model,
                    command=fallback_command,
                    schema_enforced=False,
                    schema_enforcement_error=schema_enforcement_error,
                )

            if not raw_text:
                raw_text = completed.stdout.strip()

            return ProviderResult(
                raw_text=raw_text,
                parsed_json=extract_json_value(raw_text),
                stderr=completed.stderr.strip(),
                exit_code=completed.returncode,
                latency_ms=elapsed_ms,
                provider=self.name,
                model=model,
                command=command,
                schema_enforced=True,
                schema_enforcement_error="",
            )
        finally:
            output_path.unlink(missing_ok=True)
            codex_schema_path.unlink(missing_ok=True)


class ClaudeCliAdapter(ProviderAdapter):
    name = "claude"

    def __init__(self, binary: str = "claude") -> None:
        self.binary = binary

    def build_command(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        cwd: Path,
        output_path: Path | None = None,
    ) -> list[str]:
        schema_text = schema_path.read_text(encoding="utf-8")
        command = [
            self.binary,
            "-p",
            "--output-format",
            "json",
            "--json-schema",
            schema_text,
        ]
        if model:
            command.extend(["--model", model])
        command.append(prompt)
        return command

    def _normalize_payload(self, payload: Any) -> Any | None:
        if isinstance(payload, (dict, list)):
            if isinstance(payload, dict):
                result = payload.get("result")
                if isinstance(result, (dict, list)):
                    return result
                if isinstance(result, str):
                    nested = extract_json_value(result)
                    if nested is not None:
                        return nested
                content = payload.get("content")
                if isinstance(content, list):
                    chunks: list[str] = []
                    for item in content:
                        if isinstance(item, dict):
                            text = item.get("text")
                            if isinstance(text, str):
                                chunks.append(text)
                    if chunks:
                        nested = extract_json_value("".join(chunks))
                        if nested is not None:
                            return nested
            return payload
        return None

    def run(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        timeout_sec: int,
        cwd: Path,
    ) -> ProviderResult:
        command = self.build_command(prompt=prompt, schema_path=schema_path, model=model, cwd=cwd)
        started = time.perf_counter()
        # Remove CLAUDECODE env var so `claude -p` can run inside a Claude Code session.
        env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
                cwd=str(cwd),
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise ProviderExecutionError(
                f"Claude provider timed out after {timeout_sec}s."
            ) from exc
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        raw_text = completed.stdout.strip()
        parsed = extract_json_value(raw_text)
        normalized = self._normalize_payload(parsed)

        if normalized is None and isinstance(parsed, dict):
            # As a final fallback, keep the parsed envelope for debugging.
            normalized = parsed

        return ProviderResult(
            raw_text=raw_text,
            parsed_json=normalized,
            stderr=completed.stderr.strip(),
            exit_code=completed.returncode,
            latency_ms=elapsed_ms,
            provider=self.name,
            model=model,
            command=command,
            schema_enforced=True,
            schema_enforcement_error="",
        )


class MockProviderAdapter(ProviderAdapter):
    name = "mock"

    def __init__(self, responses: list[Any] | None = None) -> None:
        self.responses = list(responses or [])
        self._lock = threading.Lock()

    def queue_response(self, value: Any) -> None:
        with self._lock:
            self.responses.append(value)

    def build_command(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        cwd: Path,
        output_path: Path | None = None,
    ) -> list[str]:
        command = ["mock-provider", "--schema", str(schema_path), "--cwd", str(cwd)]
        if model:
            command.extend(["--model", model])
        return command

    def run(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        timeout_sec: int,
        cwd: Path,
    ) -> ProviderResult:
        with self._lock:
            if not self.responses:
                raise ProviderExecutionError("Mock provider has no queued responses.")
            value = self.responses.pop(0)
        if isinstance(value, ProviderExecutionError):
            raise value
        if isinstance(value, Exception):
            raise ProviderExecutionError(str(value))
        if isinstance(value, str):
            raw_text = value
            parsed = extract_json_value(value)
        else:
            raw_text = json.dumps(value)
            parsed = value
        return ProviderResult(
            raw_text=raw_text,
            parsed_json=parsed,
            stderr="",
            exit_code=0,
            latency_ms=1,
            provider=self.name,
            model=model,
            command=self.build_command(prompt, schema_path, model, cwd),
            schema_enforced=True,
            schema_enforcement_error="",
        )


class GeminiCliAdapter(ProviderAdapter):
    """Provider adapter using the Gemini CLI (gemini --prompt)."""

    name = "gemini"

    def __init__(self, binary: str = "gemini") -> None:
        self.binary = binary

    def build_command(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        cwd: Path,
        output_path: Path | None = None,
    ) -> list[str]:
        command = [
            self.binary,
            "--output-format", "json",
            "--sandbox", "false",
            "--yolo",
        ]
        if model:
            command.extend(["--model", model])
        command.extend(["--prompt", prompt])
        return command

    def run(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        timeout_sec: int,
        cwd: Path,
    ) -> ProviderResult:
        command = self.build_command(prompt=prompt, schema_path=schema_path, model=model, cwd=cwd)
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
                cwd=str(cwd),
            )
        except subprocess.TimeoutExpired as exc:
            raise ProviderExecutionError(
                f"Gemini CLI timed out after {timeout_sec}s."
            ) from exc
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        raw_text = completed.stdout.strip()

        # Gemini CLI with --output-format json wraps response in a JSON envelope
        # with a "response" field containing the model's text output.
        parsed = extract_json_value(raw_text)
        if isinstance(parsed, dict) and "response" in parsed:
            response_text = parsed["response"]
            # The actual model output is in the response field; parse it for JSON
            nested = extract_json_value(response_text)
            if nested is not None:
                parsed = nested
            else:
                raw_text = response_text

        return ProviderResult(
            raw_text=raw_text,
            parsed_json=parsed,
            stderr=completed.stderr.strip(),
            exit_code=completed.returncode,
            latency_ms=elapsed_ms,
            provider=self.name,
            model=model,
            command=command,
            schema_enforced=False,
            schema_enforcement_error="",
        )


class GeminiApiAdapter(ProviderAdapter):
    """Provider adapter using the google-genai SDK for Gemini models."""

    name = "gemini_api"

    def build_command(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        cwd: Path,
        output_path: Path | None = None,
    ) -> list[str]:
        return ["gemini-api", "--model", model or "gemini-2.5-pro"]

    def run(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        timeout_sec: int,
        cwd: Path,
    ) -> ProviderResult:
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ProviderExecutionError(
                "GOOGLE_API_KEY environment variable is required for Gemini API provider."
            )

        try:
            from google import genai  # type: ignore[import-untyped]
            from google.genai import types  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ProviderExecutionError(
                "google-genai package is required for Gemini API provider. "
                "Install with: pip install google-genai"
            ) from exc

        schema_dict = json.loads(schema_path.read_text(encoding="utf-8"))
        client = genai.Client(api_key=api_key)
        model_name = model or "gemini-2.5-pro"

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema_dict,
        )

        started = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            raise ProviderExecutionError(
                f"Gemini API call failed: {exc}"
            ) from exc
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        raw_text = response.text or ""
        parsed = extract_json_value(raw_text)

        return ProviderResult(
            raw_text=raw_text,
            parsed_json=parsed,
            stderr="",
            exit_code=0,
            latency_ms=elapsed_ms,
            provider=self.name,
            model=model_name,
            command=self.build_command(prompt, schema_path, model, cwd),
            schema_enforced=True,
            schema_enforcement_error="",
        )


_OPENAI_COMPAT_PROVIDERS: dict[str, tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
}


class OpenAICompatibleApiAdapter(ProviderAdapter):
    """Provider adapter for OpenAI-compatible APIs (OpenAI, OpenRouter, Groq)."""

    def __init__(self, provider_name: str) -> None:
        if provider_name not in _OPENAI_COMPAT_PROVIDERS:
            raise ValueError(
                f"Unknown OpenAI-compatible provider: {provider_name}. "
                f"Available: {sorted(_OPENAI_COMPAT_PROVIDERS)}"
            )
        self.name = provider_name
        self._base_url, self._api_key_env = _OPENAI_COMPAT_PROVIDERS[provider_name]

    def build_command(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        cwd: Path,
        output_path: Path | None = None,
    ) -> list[str]:
        return [f"{self.name}-api", "--model", model or "gpt-4o"]

    def run(
        self,
        prompt: str,
        schema_path: Path,
        model: str | None,
        timeout_sec: int,
        cwd: Path,
    ) -> ProviderResult:
        try:
            import openai  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ProviderExecutionError(
                "openai package is required for OpenAI-compatible providers. "
                "Install with: pip install openai"
            ) from exc

        api_key = os.environ.get(self._api_key_env)
        if not api_key:
            raise ProviderExecutionError(
                f"{self._api_key_env} environment variable is required for {self.name} provider."
            )

        client = openai.OpenAI(api_key=api_key, base_url=self._base_url)
        model_name = model or "gpt-4o"
        schema_dict = json.loads(schema_path.read_text(encoding="utf-8"))

        started = time.perf_counter()
        schema_enforced = True
        schema_enforcement_error = ""

        # Try structured JSON schema first, fall back gracefully
        response_format: dict[str, Any] | None = {
            "type": "json_schema",
            "json_schema": {"name": "prediction", "schema": schema_dict},
        }

        for attempt_format in ("json_schema", "json_object", "none"):
            try:
                kwargs: dict[str, Any] = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "timeout": timeout_sec,
                }
                if attempt_format == "json_schema":
                    kwargs["response_format"] = response_format
                elif attempt_format == "json_object":
                    kwargs["response_format"] = {"type": "json_object"}
                    schema_enforced = False
                    schema_enforcement_error = "json_schema not supported, fell back to json_object"
                else:
                    schema_enforced = False
                    schema_enforcement_error = "json_schema and json_object not supported, raw output"

                completion = client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                if attempt_format == "none":
                    raise ProviderExecutionError(
                        f"{self.name} API call failed: {exc}"
                    ) from exc
                # Try next format
                continue

        elapsed_ms = int((time.perf_counter() - started) * 1000)

        raw_text = ""
        if completion.choices:
            raw_text = completion.choices[0].message.content or ""

        parsed = extract_json_value(raw_text)

        return ProviderResult(
            raw_text=raw_text,
            parsed_json=parsed,
            stderr="",
            exit_code=0,
            latency_ms=elapsed_ms,
            provider=self.name,
            model=model_name,
            command=self.build_command(prompt, schema_path, model, cwd),
            schema_enforced=schema_enforced,
            schema_enforcement_error=schema_enforcement_error,
        )


PROVIDER_REGISTRY: dict[str, Callable[[], ProviderAdapter]] = {
    "claude": lambda: ClaudeCliAdapter(),
    "codex": lambda: CodexCliAdapter(),
    "gemini": lambda: GeminiCliAdapter(),
    "gemini_api": lambda: GeminiApiAdapter(),
    "openai": lambda: OpenAICompatibleApiAdapter("openai"),
    "openrouter": lambda: OpenAICompatibleApiAdapter("openrouter"),
    "groq": lambda: OpenAICompatibleApiAdapter("groq"),
    "mock": lambda: MockProviderAdapter(),
}


def get_provider(name: str) -> ProviderAdapter:
    factory = PROVIDER_REGISTRY.get(name.strip().lower())
    if not factory:
        raise ValueError(
            f"Unknown provider: {name}. Available: {sorted(PROVIDER_REGISTRY)}"
        )
    return factory()
