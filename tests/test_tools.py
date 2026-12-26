from types import SimpleNamespace
from typing import Annotated, Literal

import pytest
from pydantic import Field

import simplemind as sm
from simplemind.providers import Anthropic, Groq, OpenAI
from simplemind.providers._base_tools import BaseTool

MODELS = [
    Anthropic,
    # Gemini,
    OpenAI,
    # Groq,
    # Ollama,
    # Amazon
]


def get_weather(
    location: Annotated[
        str, Field(description="The city and state, e.g. San Francisco, CA")
    ],
    unit: Annotated[
        Literal["celcius", "fahrenheit"],
        Field(description="The unit of temperature, either 'celsius' or 'fahrenheit'"),
    ] = "celcius",
):
    """
    Get the current weather in a given location
    """
    return f"42 {unit}"


def get_location():
    """Get the current location"""
    return "San Francisco,CA"


@pytest.mark.parametrize(
    "provider_cls",
    MODELS,
)
def test_single_tool_args(provider_cls):
    conv = sm.create_conversation(
        llm_model=provider_cls.DEFAULT_MODEL, llm_provider=provider_cls.NAME
    )

    conv.add_message(text="What is the weather in San Francisco?")
    data = conv.send(tools=[get_weather])
    assert "42" in data.text


@pytest.mark.parametrize(
    "provider_cls",
    MODELS,
)
def test_single_tool_no_args(provider_cls):
    conv = sm.create_conversation(
        llm_model=provider_cls.DEFAULT_MODEL, llm_provider=provider_cls.NAME
    )

    conv.add_message(text="What is my current location")
    data = conv.send(tools=[get_location])
    assert "San Francisco" in data.text


@pytest.mark.parametrize(
    "provider_cls",
    MODELS,
)
def test_single_tool_partial(provider_cls):
    conv = sm.create_conversation(
        llm_model=provider_cls.DEFAULT_MODEL, llm_provider=provider_cls.NAME
    )

    conv.add_message(text="Can you tell me the weather?")
    conv.send(tools=[get_weather])
    # Will answer something like:
    """
    I can help you check the weather, but I need to know the location you're interested in.
    Could you please provide a city and state (e.g., "Los Angeles, CA" or "New York, NY")
    where you'd like to know the weather?
    """

    conv.add_message(text="San Francisco, CA")
    data = conv.send(tools=[get_weather])
    assert "42" in data.text


@pytest.mark.parametrize(
    "provider_cls",
    MODELS,
)
def test_multiple_tools(provider_cls):
    conv = sm.create_conversation(
        llm_model=provider_cls.DEFAULT_MODEL, llm_provider=provider_cls.NAME
    )

    conv.add_message(text="What is the wheather at my current location?")
    data = conv.send(tools=[get_location, get_weather])
    assert "San Francisco" in data.text
    assert "42" in data.text


@pytest.mark.parametrize(
    "provider_cls",
    MODELS,
)
def test_tool_decorator(provider_cls):
    @sm.tool(llm_provider=provider_cls.NAME)
    def exchange_rate(currency_pair: str) -> float:
        return 7.9

    assert isinstance(exchange_rate, BaseTool)
    assert exchange_rate.name == "exchange_rate"
    assert list(exchange_rate.properties.keys()) == ["currency_pair"]


def scripted_provider(provider_cls, calls):
    provider = provider_cls(api_key="test-key")
    requests = []

    def create(*, messages, **kwargs):
        requests.append(messages.copy())
        assert len(requests) <= 2
        tool_calls = [
            SimpleNamespace(
                id=call_id,
                type="function",
                function=SimpleNamespace(name=name, arguments=args),
            )
            for call_id, name, args in calls
        ]
        message = SimpleNamespace(
            content="Checking" if len(requests) == 1 else "Done",
            tool_calls=tool_calls if len(requests) == 1 else None,
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    provider.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return provider, requests


@pytest.mark.parametrize("provider_cls", [OpenAI, Groq])
def test_parallel_tool_calls_share_one_followup(provider_cls):
    calls = [
        ("weather-1", "get_weather", '{"location":"Paris"}'),
        ("location", "get_location", "{}"),
        ("weather-2", "get_weather", '{"location":"Lyon","unit":"fahrenheit"}'),
    ]

    provider, requests = scripted_provider(provider_cls, calls)
    conversation = sm.create_conversation(llm_provider=provider.NAME)
    conversation.add_message(text="Check two cities and my location")
    response = provider.send_conversation(
        conversation, tools=[get_location, get_weather]
    )

    assert response.text == "Done"
    assert len(requests) == 2
    assistant, *results = requests[1][len(requests[0]) :]
    assert assistant["role"] == "assistant"
    assert len(results) == len(calls)
    assert assistant["content"] == "Checking"
    assert assistant["tool_calls"] == [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": args},
        }
        for call_id, name, args in calls
    ]
    assert results == [
        {"role": "tool", "tool_call_id": "weather-1", "content": "42 celcius"},
        {"role": "tool", "tool_call_id": "location", "content": "San Francisco,CA"},
        {"role": "tool", "tool_call_id": "weather-2", "content": "42 fahrenheit"},
    ]


@pytest.mark.parametrize(
    ("bad_call", "error"),
    [
        (("b", "missing", "{}"), ValueError),
        (("b", "record", "{"), ValueError),
        (("b", "record", "[]"), TypeError),
    ],
)
def test_invalid_tool_batch_fails_before_execution(bad_call, error):
    executed = []

    def record():
        executed.append(True)

    provider, requests = scripted_provider(OpenAI, [("a", "record", "{}"), bad_call])
    conversation = sm.create_conversation(llm_provider=provider.NAME)
    conversation.add_message(text="Record twice")

    with pytest.raises(error):
        provider.send_conversation(conversation, tools=[record])
    assert not executed
    assert len(requests) == 1
