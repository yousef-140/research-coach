import os
import time
import logging

import litellm
from dotenv import load_dotenv

load_dotenv()
litellm.drop_params = True
litellm.suppress_debug_info = True
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.getLogger("litellm").setLevel(logging.WARNING)
DEFAULT_MODELS = (
    "gemini/gemini-3.5-flash",
    "gemini/gemini-3.8-flash",
    "groq/openai/gpt-oss-120b",
)
FALLBACK_MODELS = [
    m.strip() for m in os.getenv("LLM_MODELS", ",".join(DEFAULT_MODELS)).split(",") if m.strip()
]
LLM_TIMEOUT = 60
LLM_RETRIES = 3

PERMANENT_ERRORS = (
    litellm.NotFoundError,
    litellm.AuthenticationError,
    litellm.BadMoreParamsError if hasattr(litellm, "BadMoreParamsError") else litellm.BadRequestError,
)


def _supports_temperature(model: str) -> bool:
    name = model.lower()
    return not (name.startswith("gemini/gemini-3") or name.startswith("gemini-3"))


def call_llm(
    messages: list,
    retries: int = LLM_RETRIES,
    timeout: int = LLM_TIMEOUT,
    json_mode: bool = False,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> str:
    kwargs = {"timeout": timeout}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if max_tokens:
        kwargs["max_tokens"] = max_tokens

    last_error = None
    for model in FALLBACK_MODELS:
        model_kwargs = dict(kwargs)
        if temperature is not None and _supports_temperature(model):
            model_kwargs["temperature"] = temperature
        for attempt in range(retries):
            try:
                response = litellm.completion(model=model, messages=messages, **model_kwargs)
                content = response.choices[0].message.content or ""
                if not content.strip():
                    raise ValueError("empty response")
                return content
            except PERMANENT_ERRORS as e:
                last_error = e
                logging.warning(f"{model}: {type(e).__name__}, skipping to next model")
                break
            except ValueError as e:
                last_error = e
                logging.warning(f"{model}: {e}, skipping to next model")
                break
            except Exception as e:
                last_error = e
                logging.warning(
                    f"{model} failed (attempt {attempt + 1}/{retries}): {type(e).__name__}"
                )
                if attempt < retries - 1:
                    time.sleep(2 ** (attempt + 1))
        logging.info(f"Moving on from {model}")

    raise RuntimeError(f"All models failed: {type(last_error).__name__}")


if __name__ == "__main__":
    print("models:", FALLBACK_MODELS)
    print(call_llm([{"role": "user", "content": "Reply with the single word: ok"}]))