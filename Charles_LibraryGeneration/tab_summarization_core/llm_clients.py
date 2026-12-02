from __future__ import annotations

import os

from langchain_openai import AzureChatOpenAI, ChatOpenAI


def llama_llm(MDA_API_KEY: str):
    return ChatOpenAI(
        api_key="unused",
        base_url="https://apimd.mdanderson.edu/dig/llm/llama31-70b/v1",
        default_headers={"Ocp-Apim-Subscription-Key": MDA_API_KEY},
        max_tokens=1000,
        temperature=0,
        model_kwargs={"stop": ["\nObservation"]},
    )


def openai_llm_4o():
    team_id = os.environ["AZURE_OPENAI_TEAM_ID"]
    model_id = os.environ["AZURE_OPENAI_MODEL_ID"]
    api_version = os.environ["AZURE_OPENAI_API_VERSION"]
    return AzureChatOpenAI(
        base_url=f"https://apimd.mdanderson.edu/dig/{team_id}/openai/deployments/{model_id}/",
        api_key=os.environ["APIM_SUBSCRIPTION_KEY"],
        api_version=api_version,
        temperature=0,
    )


def openai_llm_4omini():
    team_id = os.environ["AZURE_OPENAI_TEAM_ID"]
    model_id = "gpt-4o-mini"
    api_version = os.environ["AZURE_OPENAI_API_VERSION"]
    api_key = os.environ["APIM_SUBSCRIPTION_KEY"]
    return ChatOpenAI(
        api_key=api_key,
        base_url=f"https://apimd.mdanderson.edu/dig/{team_id}/openai/deployments/{model_id}/",
        default_headers={"api-key": api_key},
        default_query={"api-version": api_version},
        model_kwargs={"stop": ["\nObservation"]},
        temperature=0,
    )


def openai_llm_o3mini():
    team_id = os.environ["AZURE_OPENAI_TEAM_ID"]
    return AzureChatOpenAI(
        base_url=f"https://apimd.mdanderson.edu/dig/{team_id}/openai/deployments/o3-mini/",
        api_key=os.environ["APIM_SUBSCRIPTION_KEY"],
        api_version="2024-12-01-preview",
    )


def openai_llm_41():
    team_id = os.environ["AZURE_OPENAI_TEAM_ID"]
    model_id = "gpt-4.1"
    api_key = os.environ["APIM_SUBSCRIPTION_KEY"]
    return AzureChatOpenAI(
        base_url=f"https://apimd.mdanderson.edu/dig/{team_id}/openai/deployments/{model_id}/",
        api_key=api_key,
        api_version="2025-01-01-preview",
        temperature=0,
    )


def openai_llm_41_mini(temperature: float = 0):
    team_id = os.environ["AZURE_OPENAI_TEAM_ID"]
    model_id = "gpt-4.1-mini"
    api_key = os.environ["APIM_SUBSCRIPTION_KEY"]
    return AzureChatOpenAI(
        base_url=f"https://apimd-gateway.mdanderson.edu/dig/{team_id}/openai/deployments/{model_id}/",
        api_key=api_key,
        api_version="2025-01-01-preview",
        temperature=temperature,
    )
