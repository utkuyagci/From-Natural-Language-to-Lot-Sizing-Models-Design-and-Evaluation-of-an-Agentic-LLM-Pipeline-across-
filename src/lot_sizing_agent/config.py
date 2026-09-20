import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings
from langchain_core.language_models.chat_models import BaseChatModel

# Load .env into os.environ so third-party SDKs (Langfuse, OpenRouter, etc.)
# that read os.environ directly (not through pydantic-settings) see the values.
load_dotenv(override=False)


class Settings(BaseSettings):
    # ── Anthropic ──────────────────────────────────────────────────────────
    ANTHROPIC_API_KEY: str = ""

    # ── OpenRouter ─────────────────────────────────────────────────────────
    OPENROUTER_API_KEY: str = ""
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

    # ── OpenAI ─────────────────────────────────────────────────────────────
    OPENAI_API_KEY: str = ""

    # ── Provider selection ("anthropic" | "openrouter" | "openai") ─────────
    LLM_PROVIDER: str = "openrouter"

    # ── Langfuse (optional) ────────────────────────────────────────────────
    # v4 SDK reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_BASE_URL: str = "https://cloud.langfuse.com"

    # ── Agent models ───────────────────────────────────────────────────────
    # Formulation runs on the stronger model; the rest stay on flash. Deriving
    # a mathematical model from a description is not a transcription task the
    # small model handles reliably.
    ORCHESTRATOR_MODEL: str = "deepseek/deepseek-v4-flash"
    FORMULATOR_MODEL: str = "deepseek/deepseek-v4-pro"
    CODEGEN_MODEL: str = "deepseek/deepseek-v4-flash"
    DEBUGGER_MODEL: str = "deepseek/deepseek-v4-flash"

    # Pricing for the stronger model, $/million tokens. PLACEHOLDER — set these
    # to the real per-MTok prices in .env or reported costs will be wrong.
    PRO_COST_IN_PER_MTOK: float = 0.098
    PRO_COST_OUT_PER_MTOK: float = 0.196

    # ── Single-LLM baseline (separate provider/model from the agent) ──────
    SINGLE_LLM_MODEL: str = "deepseek/deepseek-v4-flash"
    SINGLE_LLM_PROVIDER: str = "openrouter"
    # Pricing in $/million tokens — DeepSeek V4 Flash via OpenRouter
    SINGLE_LLM_COST_IN_PER_MTOK: float = 0.098
    SINGLE_LLM_COST_OUT_PER_MTOK: float = 0.196

    # ── Pipeline config ────────────────────────────────────────────────────
    MAX_DEBUG_ATTEMPTS: int = 3
    SOLVER_TIMEOUT_S: int = 60
    MIP_REL_GAP: float = 1e-6

    DATASET_PATH: str = "data/lot_sizing_benchmark.json"
    REAL_DATASET_PATH: str = "data/real_lot_sizing_problems.json"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.LANGFUSE_PUBLIC_KEY and self.LANGFUSE_SECRET_KEY)


settings = Settings()


def get_llm(model: str, temperature: float = 0, provider: str | None = None) -> BaseChatModel:
    """
    Instantiate a LangChain chat model for the configured provider.
    Pass `provider` to override settings.LLM_PROVIDER for a single call.
    """
    provider = (provider or settings.LLM_PROVIDER).lower()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=model,
            temperature=temperature,
            api_key=settings.ANTHROPIC_API_KEY,
        )

    if provider == "openrouter":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            openai_api_key=settings.OPENROUTER_API_KEY,
            openai_api_base=settings.OPENROUTER_BASE_URL,
            default_headers={
                "HTTP-Referer": "https://github.com/lot-sizing-agent",
                "X-Title": "Lot Sizing Agent",
            },
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            openai_api_key=settings.OPENAI_API_KEY,
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER='{provider}'. "
        "Choose one of: anthropic, openrouter, openai"
    )


def extract_token_details(response) -> tuple[int, int]:
    """Returns (input_tokens, output_tokens) separately for cost estimation."""
    meta = response.response_metadata or {}

    usage = meta.get("usage", {})
    if usage:
        return usage.get("input_tokens", 0), usage.get("output_tokens", 0)

    token_usage = meta.get("token_usage", {})
    if token_usage:
        return token_usage.get("prompt_tokens", 0), token_usage.get("completion_tokens", 0)

    usage_meta = getattr(response, "usage_metadata", None)
    if usage_meta:
        return usage_meta.get("input_tokens", 0), usage_meta.get("output_tokens", 0)

    return 0, 0


def extract_token_count(response) -> int:
    """
    Extract total token count from a LangChain response.
    Handles both Anthropic (usage.input_tokens/output_tokens)
    and OpenAI-compatible (token_usage.prompt_tokens/completion_tokens) formats.
    """
    meta = response.response_metadata or {}

    # Anthropic format
    usage = meta.get("usage", {})
    if usage:
        return usage.get("input_tokens", 0) + usage.get("output_tokens", 0)

    # OpenAI / OpenRouter format
    token_usage = meta.get("token_usage", {})
    if token_usage:
        return token_usage.get("prompt_tokens", 0) + token_usage.get("completion_tokens", 0)

    # Fallback: check usage_metadata on the response object itself (LangChain 0.3+)
    usage_meta = getattr(response, "usage_metadata", None)
    if usage_meta:
        return usage_meta.get("input_tokens", 0) + usage_meta.get("output_tokens", 0)

    return 0
