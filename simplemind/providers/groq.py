from functools import cached_property
from typing import TYPE_CHECKING, Callable, Iterator, Type, TypeVar

import instructor
from pydantic import BaseModel

from ..logging import logger
from ..settings import settings
from ._base import BaseProvider
from ._base_tools import BaseTool
from .openai import OpenAITool, _complete_with_tools

if TYPE_CHECKING:
    from ..models import Conversation, Message

T = TypeVar("T", bound=BaseModel)


class GroqTool(OpenAITool):
    """Groq uses the Chat Completions tool message format."""


class Groq(BaseProvider):
    NAME = "groq"
    DEFAULT_MODEL = "llama3-8b-8192"
    DEFAULT_MAX_TOKENS = 1_000
    DEFAULT_KWARGS = {"max_tokens": DEFAULT_MAX_TOKENS}
    supports_streaming = True

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or settings.get_api_key(self.NAME)

    @cached_property
    def client(self):
        """The raw Groq client."""
        if not self.api_key:
            raise ValueError("Groq API key is required")
        try:
            import groq
        except ImportError as exc:
            raise ImportError(
                "Please install the `groq` package: `pip install groq`"
            ) from exc
        return groq.Groq(api_key=self.api_key)

    @cached_property
    def structured_client(self):
        """A client patched with Instructor."""
        return instructor.from_groq(self.client)

    @logger
    def send_conversation(
        self,
        conversation: "Conversation",
        tools: list[Callable | BaseTool] | None = None,
        **kwargs,
    ) -> "Message":
        """Send a conversation to the Groq API."""
        from ..models import Message

        # Format messages from conversation
        formatted_messages = [
            {"role": msg.role, "content": msg.text}
            for msg in conversation.messages
        ]

        # Set up tools if provided
        converted_tools = self.make_tools(tools)
        tools_config = (
            [t.get_input_schema() for t in converted_tools] if tools else None
        )

        # Merge all kwargs
        request_kwargs = {
            **self.DEFAULT_KWARGS,
            **kwargs,
            "model": conversation.llm_model or self.DEFAULT_MODEL,
            "messages": formatted_messages,
        }

        if tools_config:
            request_kwargs["tools"] = tools_config

        response = _complete_with_tools(
            self.client.chat.completions.create, request_kwargs, converted_tools
        )
        final_message = response.choices[0].message.content

        return Message(
            role="assistant",
            text=final_message or "",
            raw=response,
            llm_model=conversation.llm_model or self.DEFAULT_MODEL,
            llm_provider=self.NAME,
        )

    @logger
    def structured_response(self, prompt: str, response_model: Type[T], **kwargs) -> T:
        # Ensure messages are provided in kwargs
        messages = [
            {"role": "user", "content": prompt},
        ]

        response = self.structured_client.chat.completions.create(
            messages=messages,
            response_model=response_model,
            model=kwargs.pop("llm_model", self.DEFAULT_MODEL),
            **{**self.DEFAULT_KWARGS, **kwargs},
        )
        return response_model.model_validate(response)

    @logger
    def generate_text(
        self,
        prompt: str,
        *,
        llm_model: str,
        **kwargs,
    ) -> str:
        messages = [
            {"role": "user", "content": prompt},
        ]

        response = self.client.chat.completions.create(
            messages=messages,
            model=llm_model or self.DEFAULT_MODEL,
            **{**self.DEFAULT_KWARGS, **kwargs},
        )

        return str(response.choices[0].message.content)

    @logger
    def generate_stream_text(
        self,
        prompt: str,
        *,
        llm_model: str | None = None,
        **kwargs,
    ) -> Iterator[str]:
        """Generate streaming text using the Groq API."""
        messages = [
            {"role": "user", "content": prompt},
        ]

        response = self.client.chat.completions.create(
            messages=messages,
            model=llm_model or self.DEFAULT_MODEL,
            stream=True,
            **{**self.DEFAULT_KWARGS, **kwargs},
        )

        try:
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise RuntimeError(
                f"Failed to generate streaming text with Groq API: {e}"
            ) from e

    @cached_property
    def tool(self) -> Type[BaseTool]:
        """The tool implementation for Groq."""
        return GroqTool