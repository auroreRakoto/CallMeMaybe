from typing import Any
import re
from pydantic import BaseModel


class ParameterClass(BaseModel):
    """Extracts parameters from a user prompt."""

    def extract_regex_substitution_parameters(self, prompt: str) -> dict[str, Any]:
        """Extract parameters for fn_substitute_string_with_regex.

        Temporary rule-based version used before constrained decoding.
        """
        lowered_prompt = prompt.lower()

        quoted = re.findall(r"'([^']*)'|\"([^\"]*)\"", prompt)
        quoted_values = [
            first if first else second
            for first, second in quoted
        ]

        if "numbers" in lowered_prompt:
            source_string = quoted_values[0] if quoted_values else ""
            return {
                "source_string": source_string,
                "regex": r"\d+",
                "replacement": "NUMBERS",
            }

        if "vowels" in lowered_prompt:
            source_string = quoted_values[0] if quoted_values else ""
            return {
                "source_string": source_string,
                "regex": r"[aeiouAEIOU]",
                "replacement": "*",
            }

        if "substitute" in lowered_prompt and len(quoted_values) >= 3:
            return {
                "source_string": quoted_values[2],
                "regex": re.escape(quoted_values[0]),
                "replacement": quoted_values[1],
            }

        return {
            "source_string": quoted_values[0] if quoted_values else prompt,
            "regex": "",
            "replacement": "",
        }

    def extract_parameters(
        self,
        prompt: str,
        function_definition: dict[str, Any],
    ) -> dict[str, Any]:
        """Temporary parameter extraction.

        This version is only used to validate the pipeline before constrained
        decoding for parameters.
        """
        function_name = str(function_definition.get("name", ""))

        if function_name == "fn_substitute_string_with_regex":
            return self.extract_regex_substitution_parameters(prompt)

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