import json
from functools import cached_property
from typing import TYPE_CHECKING, Callable, Iterator, Type, TypeVar

import instructor
from pydantic import BaseModel

from ..logging import logger
from ..settings import settings
from ._base import BaseProvider
from ._base_tools import BaseTool

if TYPE_CHECKING:
    from ..models import Conversation, Message

T = TypeVar("T", bound=BaseModel)


class OpenAITool(BaseTool):
    def get_response_schema(self):
        assert self.is_executed(), f"Tool {self.name} was not executed."
        assert isinstance(
            self.tool_id, str
        ), f"Expected str for `tool_id` got {self.tool_id!r}"

        return {
            "role": "tool",
            "tool_call_id": self.tool_id,
            "content": self.function_result,
        }

    @logger
    def handle(self, response, messages) -> None:
        """Handle calls to this tool when invoked on its own."""
        message = response.choices[0].message
        calls = [
            call for call in message.tool_calls or [] if call.function.name == self.name
        ]
        if calls:
            _append_tool_turn(messages, message.content, calls, {self.name: self})

    def get_input_schema(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.get_properties_schema(),
                    "required": self.required,
                    "additionalProperties": False,
                },
            },
        }


def _append_tool_turn(messages, content, calls, tools_by_name):
    """Keep one assistant message and one ordered result per call ID."""
    tool_calls = []
    pending = []
    for call in calls:
        if call.function.name not in tools_by_name:
            raise ValueError(f"Unknown tool: {call.function.name}")
        args = json.loads(call.function.arguments)
        if not isinstance(args, dict):
            raise TypeError(f"Expected an object for {call.function.name} arguments")
        pending.append((tools_by_name[call.function.name], call.id, args))
        tool_calls.append(
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
        )

    messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
    for tool, call_id, args in pending:
        tool.function_result = str(tool(**args))
        tool.tool_id = call_id
        messages.append(tool.get_response_schema())


def _complete_with_tools(create, request_kwargs, tools):
    tools_by_name = {tool.name: tool for tool in tools}
    while True:
        response = create(**request_kwargs)
        message = response.choices[0].message
        if not message.tool_calls:
            return response

        try:
            _append_tool_turn(
                request_kwargs["messages"],
                message.content,
                message.tool_calls,
                tools_by_name,
            )
        finally:
            for tool in tools:
                tool.reset_result()


class OpenAI(BaseProvider):
    NAME = "openai"
    DEFAULT_MODEL = "gpt-4o-mini"
    DEFAULT_MAX_TOKENS = None
    DEFAULT_KWARGS = {}
    supports_streaming = True

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or settings.get_api_key(self.NAME)

    @cached_property
    def client(self):
        """The raw OpenAI client."""
        if not self.api_key:
            raise ValueError("OpenAI API key is required")
        try:
            import openai as oa
        except ImportError as exc:
            raise ImportError(
                "Please install the `openai` package: `pip install openai`"
            ) from exc
        return oa.OpenAI(api_key=self.api_key)

    @cached_property
    def structured_client(self):
        """A OpenAI client with Instructor."""
        return instructor.from_openai(self.client)

    @logger
    def send_conversation(
        self,
        conversation: "Conversation",
        tools: list[Callable | BaseTool] | None = None,
        **kwargs,
    ) -> "Message":
        """Send a conversation to the OpenAI API."""
        from ..models import Message

        # Format messages from conversation
        formatted_messages = [
            {"role": msg.role, "content": msg.text} for msg in conversation.messages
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
    def structured_response(
        self,
        prompt: str,
        response_model: Type[T],
        *,
        llm_model: str | None = None,
        image_url: str | None = None,
        video_url: str | None = None,
        **kwargs,
    ) -> T:
        """Get a structured response from the OpenAI API."""
        # Ensure messages are provided in kwargs
        messages = [
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ]

        """Add an image (url or base64-encoded) to the message if provided."""
        if image_url:
            messages[0]["content"].append(
                {"type": "image_url", "image_url": {"url": image_url}}
            )

        # Add a video (url or base64-encoded) to the message if provided.
        if video_url:
            messages[0]["content"].append(
                {"type": "video_url", "video_url": {"url": video_url}}
            )

        response = self.structured_client.chat.completions.create(
            messages=messages,
            model=llm_model or self.DEFAULT_MODEL,
            response_model=response_model,
            **{**self.DEFAULT_KWARGS, **kwargs},
        )
        return response_model.model_validate(response)

    @logger
    def generate_text(
        self,
        prompt: str,
        *,
        llm_model: str | None = None,
        image_url: str | None = None,
        video_url: str | None = None,
        **kwargs,
    ):
        """Generate text using the OpenAI API."""
        messages = [
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ]

        """Add an image (url or base64-encoded) to the message if provided."""
        if image_url:
            messages[0]["content"].append(
                {"type": "image_url", "image_url": {"url": image_url}}
            )

        # Add a video (url or base64-encoded) to the message if provided.
        if video_url:
            messages[0]["content"].append(
                {"type": "video_url", "video_url": {"url": video_url}}
            )

        response = self.client.chat.completions.create(
            messages=messages,
            model=llm_model or self.DEFAULT_MODEL,
            **{**self.DEFAULT_KWARGS, **kwargs},
        )
        return response.choices[0].message.content

    @logger
    def generate_stream_text(
        self,
        prompt: str,
        *,
        llm_model: str | None = None,
        image_url: str | None = None,
        video_url: str | None = None,
        **kwargs,
    ) -> Iterator[str]:
        """Generate streaming text using the OpenAI API.

        Yields chunks of text as they are generated by the model.
        """
        messages = [
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ]

        """Add an image (url or base64-encoded) to the message if provided."""
        if image_url:
            messages[0]["content"].append(
                {"type": "image_url", "image_url": {"url": image_url}}
            )

        # Add a video (url or base64-encoded) to the message if provided.
        if video_url:
            messages[0]["content"].append(
                {"type": "video_url", "video_url": {"url": video_url}}
            )

        response = self.client.chat.completions.create(
            messages=messages,
            model=llm_model or self.DEFAULT_MODEL,
            stream=True,  # Enable streaming
            **{**self.DEFAULT_KWARGS, **kwargs},
        )

        for chunk in response:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content

    @cached_property
    def tool(self) -> Type[BaseTool]:
        """The tool implementation for OpenAI."""
        return OpenAITool
