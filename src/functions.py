from typing import Any
import numpy as np
from pydantic import BaseModel, ConfigDict

from llm_sdk.llm_sdk import Small_LLM_Model

from src.tokens import to_token_id_list, normalize_logits


def log_softmax(values: np.ndarray) -> np.ndarray:
    """Compute a numerically stable log softmax with numpy."""
    max_value = float(np.max(values))
    shifted_values = values - max_value
    log_sum = float(np.log(np.sum(np.exp(shifted_values))))
    result: np.ndarray = shifted_values - log_sum
    return result


class FunctionClass(BaseModel):
    """Chooses the best function for a prompt using the LLM."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: Small_LLM_Model
    functions: list[dict[str, Any]]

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

    def score_candidate_function(
        self,
        prompt: str,
        function_name: str,
    ) -> float:
        """Score a candidate function name with the LLM."""
        base_prompt = self.build_prompt(prompt)

        prefix_ids = to_token_id_list(self.model.encode(base_prompt))
        candidate_ids = to_token_id_list(
            self.model.encode(f" {function_name}")
        )

        if len(prefix_ids) == 0 or len(candidate_ids) == 0:
            return float("-inf")

        score = 0.0
        current_ids = prefix_ids.copy()

        for token_id in candidate_ids:
            logits_raw = self.model.get_logits_from_input_ids(current_ids)
            logits = normalize_logits(logits_raw)

            if logits.ndim == 3:
                next_token_logits = logits[0, -1, :]
            elif logits.ndim == 2:
                next_token_logits = logits[-1, :]
            elif logits.ndim == 1:
                next_token_logits = logits
            else:
                raise ValueError(f"Unexpected logits shape: {logits.shape}")

            token_index = int(token_id)
            token_log_probs = log_softmax(next_token_logits)
            score += float(token_log_probs[token_index])

            current_ids.append(token_index)

        return score / len(candidate_ids)

    def choose_top_functions(self, prompt: str, top_n: int) -> list[str]:
        """Choose the top N best functions using the LLM."""
        function_names = self.get_function_names()

        if not function_names:
            raise ValueError("No function definitions available")

        scored_functions: list[tuple[float, str]] = []

        for function_name in function_names:
            score = self.score_candidate_function(prompt, function_name)
            scored_functions.append((score, function_name))

        scored_functions.sort(reverse=True)

        top_function_names: list[str] = []

        for _, function_name in scored_functions[:top_n]:
            top_function_names.append(function_name)

        return top_function_names
