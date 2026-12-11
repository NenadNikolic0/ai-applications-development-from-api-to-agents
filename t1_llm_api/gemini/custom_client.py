import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.base_client import AIClient


class CustomGeminiAIClient(AIClient):
    """
    Custom HTTP client for Google Gemini API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, demonstrating how to interact with Gemini's API directly
    and handle its Server-Sent Events (SSE) streaming format.
    """

    def response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a synchronous response using raw HTTP POST request.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters like max_tokens (default: 1024).

        Returns:
            Message: The AI's response message.

        Raises:
            ValueError: If the API response contains no candidates.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            The URL is constructed by appending ':generateContent' to the model endpoint.
            Uses 'x-goog-api-key' header for authentication.
            Response candidates contain content parts that are concatenated.
        """
        url = f"{self._endpoint}/{self._model_name}:generateContent"
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        request_data = self._request_body(messages, **kwargs)

        response = requests.post(url=url, headers=headers, json=request_data)

        if response.status_code != 200:
            raise Exception(f"HTTP {response.status_code}: {response.text}")

        candidates = response.json().get("candidates", [])
        if not candidates:
            raise ValueError("No candidates present in the response")

        content = self._candidate_text(candidates[0])
        print(content)
        return Message(Role.ASSISTANT, content)

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with Server-Sent Events (SSE).

        The response is streamed using Gemini's SSE format, with text chunks
        printed immediately as they arrive.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters like max_tokens (default: 1024).

        Returns:
            Message: The complete AI response message after all chunks are received.

        Note:
            The URL is constructed with ':streamGenerateContent?alt=sse' endpoint.
            Uses Server-Sent Events (SSE) format where each line starts with "data: ".
            Each SSE chunk contains candidates with content parts.
            Each text chunk is printed to stdout as it arrives.
        """
        url = f"{self._endpoint}/{self._model_name}:streamGenerateContent?alt=sse"
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        request_data = self._request_body(messages, **kwargs)

        contents = []
        async with aiohttp.ClientSession() as session:
            async with session.post(url=url, headers=headers, json=request_data) as response:
                if response.status != 200:
                    raise Exception(f"HTTP {response.status}: {await response.text()}")

                # SSE: every line `data: {...}` is a full GenerateContentResponse with a piece of the text
                async for raw_line in response.content:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data: "):
                        continue

                    chunk = json.loads(line[len("data: "):])
                    candidates = chunk.get("candidates", [])
                    if not candidates:
                        continue
                    text = self._candidate_text(candidates[0])
                    if text:
                        print(text, end="", flush=True)
                        contents.append(text)
        print()

        return Message(Role.ASSISTANT, "".join(contents))

    def _request_body(self, messages: list[Message], **kwargs) -> dict:
        return {
            "systemInstruction": {"parts": [{"text": self._system_prompt}]},
            # Gemini knows only `user` and `model` roles (assistant -> model)
            "contents": [
                {
                    "role": "model" if message.role == Role.ASSISTANT else "user",
                    "parts": [{"text": message.content}],
                }
                for message in messages
            ],
            "generationConfig": {"maxOutputTokens": kwargs.get("max_tokens", 1024)},
        }

    @staticmethod
    def _candidate_text(candidate: dict) -> str:
        parts = candidate.get("content", {}).get("parts", [])
        # Skip thought summaries, keep only the answer text
        return "".join(part.get("text", "") for part in parts if not part.get("thought"))
