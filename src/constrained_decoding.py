from itertools import product
from typing import Any
import json
import re

import numpy as np
from pydantic import BaseModel, ConfigDict

from llm_sdk.llm_sdk import Small_LLM_Model

from src.tokens import normalize_logits, to_token_id_list
from src.functions import FunctionClass


class ConstrainedDecoder(BaseModel):
    """Decode function calls by constraining generation to valid candidates."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: Small_LLM_Model
    functions: list[dict[str, Any]]

    max_candidates: int = 1024
    max_values_per_parameter: int = 10

    def build_context_prompt(self, user_prompt: str) -> str:
        """Build the prompt used as context before constrained decoding."""
        function_lines: list[str] = []

        for function in self.functions:
            name = str(function.get("name", ""))
            description = str(function.get("description", ""))
            function_lines.append(f"- {name}: {description}")

        available_functions = "\n".join(function_lines)

        return (
            "You are a function calling system.\n"
            "Return the best function call as JSON.\n"
            "The JSON object must contain exactly these keys: "
            "prompt, name, parameters.\n\n"
            f"Available functions:\n{available_functions}\n\n"
            f"User request: {user_prompt}\n"
            "JSON:"
        )

    def get_quoted_values(self, prompt: str) -> list[str]:
        """Return all quoted values from the prompt."""
        quoted = re.findall(r"'([^']*)'|\"([^\"]*)\"", prompt)
        values: list[str] = []

        for first, second in quoted:
            if first:
                values.append(first)
            else:
                values.append(second)

        return self.unique_limited(values)

    def get_words(self, prompt: str) -> list[str]:
        """Return useful word candidates from the prompt."""
        words = re.findall(r"[A-Za-zÀ-ÿ0-9_+-]+", prompt)

        filtered_words: list[str] = []

        ignored_words = {
            "the",
            "a",
            "an",
            "to",
            "with",
            "in",
            "of",
            "and",
            "or",
            "is",
            "are",
            "what",
            "please",
            "function",
            "call",
            "replace",
            "substitute",
            "reverse",
            "greet",
            "sum",
            "add",
        }

        for word in words:
            if word.lower() not in ignored_words:
                filtered_words.append(word)

        return self.unique_limited(filtered_words)

    def get_numbers(self, prompt: str) -> list[float]:
        """Return numeric candidates from the prompt."""
        matches = re.findall(r"-?\d+(?:\.\d+)?", prompt)
        numbers: list[float] = []

        for match in matches:
            numbers.append(float(match))

        if not numbers:
            numbers.append(0.0)

        return numbers[: self.max_values_per_parameter]

    def unique_limited(self, values: list[str]) -> list[str]:
        """Remove duplicates while preserving order and limit the result."""
        result: list[str] = []

        for value in values:
            if value not in result:
                result.append(value)

        return result[: self.max_values_per_parameter]

    def get_string_candidates(self, prompt: str) -> list[str]:
        """Return possible string values for a parameter."""
        quoted_values = self.get_quoted_values(prompt)
        word_values = self.get_words(prompt)

        candidates = quoted_values + word_values

        if not candidates:
            candidates.append("")

        return self.unique_limited(candidates)

    def get_boolean_candidates(self, prompt: str) -> list[bool]:
        """Return possible boolean values for a parameter."""
        lowered_prompt = prompt.lower()

        true_words = ["true", "yes", "y", "oui", "vrai"]
        false_words = ["false", "no", "n", "non", "faux"]

        for word in true_words:
            if word in lowered_prompt:
                return [True, False]

        for word in false_words:
            if word in lowered_prompt:
                return [False, True]

        return [False, True]

    def get_parameter_candidates(
        self,
        prompt: str,
        parameter_type: str,
    ) -> list[Any]:
        """Return possible values for one parameter type."""
        if parameter_type == "string":
            return self.get_string_candidates(prompt)

        if parameter_type == "number":
            return self.get_numbers(prompt)

        if parameter_type == "integer":
            numbers = self.get_numbers(prompt)
            return [int(number) for number in numbers]

        if parameter_type == "boolean":
            return self.get_boolean_candidates(prompt)

        if parameter_type == "array":
            quoted_values = self.get_quoted_values(prompt)
            return [quoted_values]

        if parameter_type == "object":
            return [{}]

        return [None]

    def build_candidates_for_function(
        self,
        prompt: str,
        function_definition: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Build valid JSON candidates for one selected function."""
        function_name = str(function_definition.get("name", ""))
        parameter_objects = self.build_parameter_objects(
            prompt,
            function_definition,
        )

        candidates: list[dict[str, Any]] = []

        for parameters in parameter_objects:
            candidates.append(
                {
                    "prompt": prompt,
                    "name": function_name,
                    "parameters": parameters,
                }
            )

            if len(candidates) >= self.max_candidates:
                break

        return candidates

    def build_parameter_objects(
        self,
        prompt: str,
        function_definition: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Build possible parameter objects for a function definition."""
        parameters_definition = function_definition.get("parameters", {})

        if not isinstance(parameters_definition, dict):
            return [{}]

        parameter_names: list[str] = []
        parameter_values: list[list[Any]] = []

        for parameter_name, parameter_info in parameters_definition.items():
            if not isinstance(parameter_info, dict):
                continue

            parameter_type = str(parameter_info.get("type", ""))
            candidates = self.get_parameter_candidates(prompt, parameter_type)

            parameter_names.append(str(parameter_name))
            parameter_values.append(candidates)

        if not parameter_names:
            return [{}]

        parameter_objects: list[dict[str, Any]] = []

        for combination in product(*parameter_values):
            parameter_object: dict[str, Any] = {}

            for index, value in enumerate(combination):
                parameter_object[parameter_names[index]] = value

            parameter_objects.append(parameter_object)

            if len(parameter_objects) >= self.max_candidates:
                break

        return parameter_objects

    def build_valid_call_candidates(
        self,
        prompt: str,
    ) -> list[dict[str, Any]]:
        """Build all valid function call candidates."""
        candidates: list[dict[str, Any]] = []

        for function_definition in self.functions:
            function_name = str(function_definition.get("name", ""))
            parameter_objects = self.build_parameter_objects(
                prompt,
                function_definition,
            )

            for parameters in parameter_objects:
                candidates.append(
                    {
                        "prompt": prompt,
                        "name": function_name,
                        "parameters": parameters,
                    }
                )

                if len(candidates) >= self.max_candidates:
                    return candidates

        return candidates

    def candidate_to_json(self, candidate: dict[str, Any]) -> str:
        """Convert a candidate to a stable JSON string."""
        ordered_candidate = {
            "prompt": candidate["prompt"],
            "name": candidate["name"],
            "parameters": candidate["parameters"],
        }

        return json.dumps(
            ordered_candidate,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def get_next_token_logits(self, current_ids: list[int]) -> np.ndarray:
        """Return logits for the next token."""
        logits_raw = self.model.get_logits_from_input_ids(current_ids)
        logits = normalize_logits(logits_raw)

        if logits.ndim == 3:
            return logits[0, -1, :]

        if logits.ndim == 2:
            return logits[-1, :]

        if logits.ndim == 1:
            return logits

        raise ValueError(f"Unexpected logits shape: {logits.shape}")

    def constrained_decode_from_candidates(
        self,
        context_prompt: str,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Decode by allowing only tokens that continue valid candidates."""
        if not candidates:
            raise ValueError("No valid candidates available")

        context_ids = to_token_id_list(self.model.encode(context_prompt))

        encoded_candidates: list[list[int]] = []
        candidate_by_tokens: dict[tuple[int, ...], dict[str, Any]] = {}

        for candidate in candidates:
            candidate_json = " " + self.candidate_to_json(candidate)
            candidate_ids = to_token_id_list(self.model.encode(candidate_json))

            if not candidate_ids:
                continue

            encoded_candidates.append(candidate_ids)
            candidate_by_tokens[tuple(candidate_ids)] = candidate

        if not encoded_candidates:
            raise ValueError("No encodable candidates available")

        generated_ids: list[int] = []
        current_ids = context_ids.copy()

        while True:
            active_candidates = [
                candidate_ids
                for candidate_ids in encoded_candidates
                if candidate_ids[: len(generated_ids)] == generated_ids
            ]

            for candidate_ids in active_candidates:
                if len(candidate_ids) == len(generated_ids):
                    return candidate_by_tokens[tuple(candidate_ids)]

            allowed_tokens: list[int] = []

            for candidate_ids in active_candidates:
                if len(candidate_ids) > len(generated_ids):
                    next_token = candidate_ids[len(generated_ids)]

                    if next_token not in allowed_tokens:
                        allowed_tokens.append(next_token)

            if not allowed_tokens:
                raise ValueError("Constrained decoding reached a dead end")

            next_token_logits = self.get_next_token_logits(current_ids)

            best_token = allowed_tokens[0]
            best_score = float(next_token_logits[best_token])

            for token in allowed_tokens[1:]:
                score = float(next_token_logits[token])

                if score > best_score:
                    best_score = score
                    best_token = token

            generated_ids.append(best_token)
            current_ids.append(best_token)

    def decode_prompt(self, prompt: str) -> dict[str, Any]:
        """Decode one prompt into a valid function call."""
        function_selector = FunctionClass(
            model=self.model,
            functions=self.functions,
        )

        selected_function_name = function_selector.choose_function(prompt)
        selected_function = function_selector.get_function_by_name(
            selected_function_name,
        )

        context_prompt = self.build_context_prompt(prompt)
        candidates = self.build_candidates_for_function(
            prompt=prompt,
            function_definition=selected_function,
        )

        return self.constrained_decode_from_candidates(
            context_prompt,
            candidates,
        )
