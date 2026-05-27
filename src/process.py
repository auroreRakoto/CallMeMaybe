from typing import Any

from pydantic import BaseModel

from src.constrained_decoding import ConstrainedDecoder


class ProcessPrompts(BaseModel):
    """Processes prompts into function call objects."""

    decoder: ConstrainedDecoder
    prompts: list[dict[str, str]]

    def process_prompt(self, prompt: str) -> dict[str, Any]:
        """Convert one natural-language prompt into a function call object."""
        return self.decoder.decode_prompt(prompt)

    def process_all(self) -> list[dict[str, Any]]:
        """Process all input prompts."""
        results: list[dict[str, Any]] = []

        for item in self.prompts:
            prompt = item.get("prompt")

            if prompt is None:
                raise ValueError("Each input item must contain a prompt key")

            results.append(self.process_prompt(prompt))

        return results
