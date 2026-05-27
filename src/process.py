from typing import Any

from pydantic import BaseModel

from src.functions import FunctionClass
from src.parameters import ParameterClass


class ProcessPrompts(BaseModel):
    """Processes prompts into function call objects."""

    functionClass: FunctionClass
    parametersClass: ParameterClass
    prompts: list[dict[str, str]]

    def process_prompt(self, prompt: str) -> dict[str, Any]:
        """Convert one natural-language prompt into a function call object."""
        function_name = self.functionClass.choose_function(prompt)
        function_definition = self.functionClass.get_function_by_name(function_name)
        parameters = self.parametersClass.extract_parameters(
            prompt,
            function_definition,
        )

        return {
            "prompt": prompt,
            "name": function_name,
            "parameters": parameters,
        }

    def process_all(self) -> list[dict[str, Any]]:
        """Process all input prompts."""
        results: list[dict[str, Any]] = []

        for item in self.prompts:
            results.append(self.process_prompt(item["prompt"]))

        return results
