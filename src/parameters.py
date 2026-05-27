from typing import Any
import re
from pydantic import BaseModel


class ParameterClass(BaseModel):
    """Extracts parameters from a user prompt using the function definition."""

    def get_quoted_values(self, prompt: str) -> list[str]:
        """Return all values written between single or double quotes."""
        quoted = re.findall(r"'([^']*)'|\"([^\"]*)\"", prompt)

        quoted_values: list[str] = []

        for first, second in quoted:
            if first:
                quoted_values.append(first)
            else:
                quoted_values.append(second)

        return quoted_values

    def get_numbers(self, prompt: str) -> list[float]:
        """Return all numbers found in the prompt."""
        matches = re.findall(r"-?\d+(?:\.\d+)?", prompt)

        numbers: list[float] = []

        for match in matches:
            numbers.append(float(match))

        return numbers

    def extract_string_parameter(
        self,
        parameter_name: str,
        prompt: str,
        quoted_values: list[str],
        string_index: int,
    ) -> str:
        """Extract a string parameter without using function-specific hardcode."""
        if string_index < len(quoted_values):
            return quoted_values[string_index]

        words = prompt.split()

        if words:
            return words[-1]

        return ""

    def extract_number_parameter(
        self,
        numbers: list[float],
        number_index: int,
    ) -> float:
        """Extract a number parameter without using function-specific hardcode."""
        if number_index < len(numbers):
            return numbers[number_index]

        return 0.0

    def extract_boolean_parameter(self, prompt: str) -> bool:
        """Extract a boolean parameter from the prompt."""
        lowered_prompt = prompt.lower()

        true_words = ["true", "yes", "y", "oui", "vrai"]
        false_words = ["false", "no", "n", "non", "faux"]

        for word in true_words:
            if word in lowered_prompt:
                return True

        for word in false_words:
            if word in lowered_prompt:
                return False

        return False

    def extract_parameters(
        self,
        prompt: str,
        function_definition: dict[str, Any],
    ) -> dict[str, Any]:
        """Extract parameters using only the function definition."""
        parameters_definition = function_definition.get("parameters", {})

        if not isinstance(parameters_definition, dict):
            return {}

        parameters: dict[str, Any] = {}

        quoted_values = self.get_quoted_values(prompt)
        numbers = self.get_numbers(prompt)

        string_index = 0
        number_index = 0

        for parameter_name, parameter_info in parameters_definition.items():
            if not isinstance(parameter_info, dict):
                continue

            parameter_type = parameter_info.get("type")

            if parameter_type == "string":
                parameters[parameter_name] = self.extract_string_parameter(
                    parameter_name=parameter_name,
                    prompt=prompt,
                    quoted_values=quoted_values,
                    string_index=string_index,
                )
                string_index += 1

            elif parameter_type == "number":
                parameters[parameter_name] = self.extract_number_parameter(
                    numbers=numbers,
                    number_index=number_index,
                )
                number_index += 1

            elif parameter_type == "integer":
                value = self.extract_number_parameter(
                    numbers=numbers,
                    number_index=number_index,
                )
                parameters[parameter_name] = int(value)
                number_index += 1

            elif parameter_type == "boolean":
                parameters[parameter_name] = self.extract_boolean_parameter(prompt)

            elif parameter_type == "array":
                parameters[parameter_name] = quoted_values

            elif parameter_type == "object":
                parameters[parameter_name] = {}

        return parameters
