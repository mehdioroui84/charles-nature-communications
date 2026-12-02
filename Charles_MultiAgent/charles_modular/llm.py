"""LLM factory and active model selection."""

import os

from langchain_openai import AzureChatOpenAI, ChatOpenAI

_PROVIDER = os.getenv("CHARLES_LLM_PROVIDER", "openai").lower()
ACTIVE_LLM = (
    os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1-mini") if _PROVIDER == "azure"
    else "41_mini" if _PROVIDER == "institutional"
    else os.getenv("CHARLES_MODEL", "gpt-4.1-mini")
)


def openai_llm_4o(temperature: float = 0.0):
    team_id = os.environ["AZURE_OPENAI_TEAM_ID"]
    model_id = os.environ["AZURE_OPENAI_MODEL_ID"]
    api_version = os.environ["AZURE_OPENAI_API_VERSION"]
    api_key = os.environ["APIM_SUBSCRIPTION_KEY"]
    return ChatOpenAI(
        api_key="unused",
        base_url=f"https://apimd.mdanderson.edu/dig/{team_id}/openai/deployments/{model_id}/",
        default_headers={"api-key": api_key},
        default_query={"api-version": api_version},
        temperature=temperature,
    )


def openai_llm_41(temperature=0):
    team_id = os.environ["AZURE_OPENAI_TEAM_ID"]
    model_id = "gpt-4.1"
    api_key = os.environ["APIM_SUBSCRIPTION_KEY"]
    return AzureChatOpenAI(
        base_url=f"https://apimd.mdanderson.edu/dig/{team_id}/openai/deployments/{model_id}/",
        api_key=api_key,
        api_version="2025-01-01-preview",
        temperature=temperature,
    )


def openai_llm_41_mini(temperature=0):
    team_id = os.environ["AZURE_OPENAI_TEAM_ID"]
    model_id = "gpt-4.1-mini"
    api_key = os.environ["APIM_SUBSCRIPTION_KEY"]
    return AzureChatOpenAI(
        base_url=f"https://apimd.mdanderson.edu/dig/{team_id}/openai/deployments/{model_id}/",
        api_key=api_key,
        api_version="2025-01-01-preview",
        temperature=temperature,
    )


def get_active_llm(temperature: float = 0.0):
    provider = os.getenv("CHARLES_LLM_PROVIDER", "openai").lower()
    if provider == "openai":
        return ChatOpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model=ACTIVE_LLM,
            temperature=temperature,
        )
    if provider == "azure":
        return AzureChatOpenAI(
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            api_version=os.environ["AZURE_OPENAI_API_VERSION"],
            temperature=temperature,
        )
    if provider != "institutional":
        raise ValueError("CHARLES_LLM_PROVIDER must be openai, azure, or institutional")
    if ACTIVE_LLM == "4o":
        return openai_llm_4o(temperature=temperature)
    if ACTIVE_LLM == "41":
        return openai_llm_41(temperature=temperature)
    if ACTIVE_LLM == "41_mini":
        return openai_llm_41_mini(temperature=temperature)
    raise ValueError(f"Unknown ACTIVE_LLM: {ACTIVE_LLM}")
