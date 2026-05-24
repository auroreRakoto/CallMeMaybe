from typing import Any

from pydantic import BaseModel, ConfigDict

from llm_sdk.llm_sdk import Small_LLM_Model

import re


class Process(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: Small_LLM_Model
    functions: list[dict[str, Any]]
    prompts: list[dict[str, str]]

    def get_function_by_name(self, name: str) -> dict[str, Any]:
        """Return the function definition matching the given function name."""
        for function in self.functions:
            if function["name"] == name:
                return function

        raise ValueError(f"Unknown function name: {name}")

    def get_function_names(self) -> list[str]:
        """Return all available function names."""
        return [str(function["name"]) for function in self.functions]

    def choose_function(self, prompt: str) -> str:
        """Temporary function selection.

        For now, this uses simple keyword matching only to validate the pipeline.
        Later, this function must use the LLM.
        """
        lowered_prompt = prompt.lower()

        for function in self.functions:
            description = str(function.get("description", "")).lower()

            if (
                "add" in description
                and ("sum" in lowered_prompt or "add" in lowered_prompt)
            ):
                return str(function["name"])

            if "greet" in description and "greet" in lowered_prompt:
                return str(function["name"])

            if "reverse" in description and "reverse" in lowered_prompt:
                return str(function["name"])

            if "square root" in description and "square root" in lowered_prompt:
                return str(function["name"])

            if (
                "replace" in description
                and (
                    "replace" in lowered_prompt
                    or "substitute" in lowered_prompt
                )
            ):
                return str(function["name"])

        return str(self.functions[0]["name"])

    def extract_parameters(
        self,
        prompt: str,
        function_definition: dict[str, Any],
    ) -> dict[str, Any]:
        """Temporary parameter extraction.

        This version is only used to validate the pipeline before constrained decoding.
        """
        parameters_definition = function_definition.get("parameters", {})

        if not isinstance(parameters_definition, dict):
            return {}

        parameters: dict[str, Any] = {}

        for parameter_name, parameter_info in parameters_definition.items():
            if not isinstance(parameter_info, dict):
                continue

            parameter_type = parameter_info.get("type")

            if parameter_type == "number":
                numbers = re.findall(r"-?\d+(?:\.\d+)?", prompt)
                index = len(parameters)

                if index < len(numbers):
                    parameters[parameter_name] = float(numbers[index])

            elif parameter_type == "string":
                quoted = re.findall(r"'([^']*)'|\"([^\"]*)\"", prompt)

                if quoted:
                    first_match = quoted[0]
                    value = first_match[0] if first_match[0] else first_match[1]
                    parameters[parameter_name] = value
                else:
                    words = prompt.split()
                    parameters[parameter_name] = words[-1] if words else ""

            elif parameter_type == "boolean":
                lowered_prompt = prompt.lower()
                parameters[parameter_name] = (
                    "true" in lowered_prompt
                    or "yes" in lowered_prompt
                )

        return parameters

    def process_prompt(self, prompt: str) -> dict[str, Any]:
        """Convert one natural-language prompt into a function call object."""
        function_name = self.choose_function(prompt)
        function_definition = self.get_function_by_name(function_name)
        parameters = self.extract_parameters(prompt, function_definition)

        return {
            "prompt": prompt,
            "name": function_name,
            "parameters": parameters,
        }

    def build_prompt(self, user_prompt: str) -> str:
        """Build the instruction prompt sent to the LLM."""
        return (
            "Choose the correct function for this user request.\n"
            f"User request: {user_prompt}\n"
            f"Available functions: {self.functions}\n"
            "Return only the function name."
        )

    def process_all(self) -> list[dict[str, Any]]:
        """Process all input prompts."""
        results: list[dict[str, Any]] = []

        for item in self.prompts:
            results.append(self.process_prompt(item["prompt"]))

        return results
