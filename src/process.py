from typing import Any

import re
import torch
from pydantic import BaseModel, ConfigDict

from llm_sdk.llm_sdk import Small_LLM_Model


class Process(BaseModel):
    """Processes prompts into function call objects."""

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

    def build_prompt(self, user_prompt: str) -> str:
        """Build the instruction prompt sent to the LLM."""
        function_lines: list[str] = []

        for function in self.functions:
            name = str(function.get("name", ""))
            description = str(function.get("description", ""))
            function_lines.append(f"- {name}: {description}")

        available_functions = "\n".join(function_lines)

        return (
            "You are a function calling router.\n"
            "Choose the single best function for the user request.\n"
            "Only answer with one function name from the list.\n\n"
            f"Available functions:\n{available_functions}\n\n"
            f"User request: {user_prompt}\n"
            "Function name:"
        )

    def to_token_id_list(self, token_ids: Any) -> list[int]:
        """Convert SDK token ids output to a plain Python list of integers."""
        if isinstance(token_ids, torch.Tensor):
            return [int(token_id) for token_id in token_ids.reshape(-1).cpu().tolist()]

        if isinstance(token_ids, list):
            result: list[int] = []

            for token_id in token_ids:
                if isinstance(token_id, torch.Tensor):
                    result.extend(
                        int(value)
                        for value in token_id.reshape(-1).cpu().tolist()
                    )
                elif isinstance(token_id, list):
                    result.extend(int(value) for value in token_id)
                else:
                    result.append(int(token_id))

            return result

        raise TypeError(f"Unsupported token ids type: {type(token_ids)}")  

    def normalize_logits(self, logits_raw: Any) -> torch.Tensor:
        """Convert SDK logits output to a torch Tensor."""
        if isinstance(logits_raw, torch.Tensor):
            return logits_raw

        if isinstance(logits_raw, tuple):
            return self.normalize_logits(logits_raw[0])

        if isinstance(logits_raw, list):
            if len(logits_raw) == 0:
                raise ValueError("Empty logits list returned by model")

            first_item = logits_raw[0]

            if isinstance(first_item, torch.Tensor):
                return first_item

            return torch.tensor(logits_raw)

        raise TypeError(f"Unsupported logits type: {type(logits_raw)}")

    def score_candidate_function(
        self,
        prompt: str,
        function_name: str,
    ) -> float:
        """Score a candidate function name with the LLM."""
        base_prompt = self.build_prompt(prompt)

        prefix_ids = self.to_token_id_list(self.model.encode(base_prompt))
        candidate_ids = self.to_token_id_list(self.model.encode(f" {function_name}"))

        if len(prefix_ids) == 0 or len(candidate_ids) == 0:
            return float("-inf")

        score = 0.0
        current_ids = prefix_ids.copy()

        for token_id in candidate_ids:
            logits_raw = self.model.get_logits_from_input_ids(current_ids)
            logits = self.normalize_logits(logits_raw)

            if logits.dim() == 3:
                next_token_logits = logits[0, -1, :]
            elif logits.dim() == 2:
                next_token_logits = logits[-1, :]
            elif logits.dim() == 1:
                next_token_logits = logits
            else:
                raise ValueError(
                    f"Unexpected logits shape: {tuple(logits.shape)}"
                )

            token_index = int(token_id)
            log_probs = torch.log_softmax(next_token_logits, dim=-1)
            score += float(log_probs[token_index].item())

            current_ids.append(token_index)

        return score / len(candidate_ids)
    def choose_function(self, prompt: str) -> str:
        """Choose the best function using the LLM."""
        function_names = self.get_function_names()

        if not function_names:
            raise ValueError("No function definitions available")

        best_name = function_names[0]
        best_score = float("-inf")

        for function_name in function_names:
            score = self.score_candidate_function(prompt, function_name)

            if score > best_score:
                best_score = score
                best_name = function_name

        return best_name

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

    def process_all(self) -> list[dict[str, Any]]:
        """Process all input prompts."""
        results: list[dict[str, Any]] = []

        for item in self.prompts:
            results.append(self.process_prompt(item["prompt"]))

        return results