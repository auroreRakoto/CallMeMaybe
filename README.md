*This project has been created as part of the 42 curriculum by c'equt qurrqkot.*

# CallMeMaybe — Function calling with constrained decoding

## Description
CallMeMaybe is a Python project that demonstrates how to translate natural
language prompts into structured function calls using a constrained decoding
approach. Instead of returning human-readable answers, the system selects the
appropriate function name and typed arguments and outputs a JSON array of calls
to `data/output/function_calling_results.json`.

The project focuses on reliability with small LLMs by constraining token
generation to guarantee valid, schema-compliant JSON outputs.

## Instructions

Requirements

- Python 3.10+
- `numpy`, `pydantic`
- Development tools: `flake8`, `mypy`

Recommended: use a virtual environment (venv). The project uses an included
`llm_sdk` wrapper; ensure it is placed next to `src/` if needed.

Common commands

Install dependencies (example using pip):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # or install numpy pydantic flake8 mypy
```

Run the program (default data paths):

```bash
uv run python -m src
```

Run with explicit files:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

Lint and type-check

```bash
make lint
```

The provided `Makefile` includes `install`, `run`, `debug`, `clean`, and
`lint` targets as required by the subject.

## Algorithm explanation

Constrained decoding enforces valid JSON generation token-by-token. At each
generation step the model logits are filtered so that only tokens that keep the
partial output syntactically valid and schema-compliant remain selectable. The
pipeline overview:

1. Tokenize the prompt and build initial context.
2. At each token step, compute logits with `get_logits_from_input_ids`.
3. Consult the vocabulary and the expected schema to determine allowed next
   token strings (e.g., digits for numbers, quoted strings, punctuation).
4. Mask logits for all disallowed tokens (set to -inf) and sample or take the
   top token among allowed tokens.
5. Continue until the JSON object for the function call is complete.

This guarantees 100% parseable JSON output and enforces types defined in
`functions_definition.json`.

## Design decisions

- Use `pydantic` models to validate and cast function parameters early.
- Rely on the provided `llm_sdk` wrapper for logits and vocabulary access.
- Keep decoding deterministic where possible to improve reproducibility.
- Validate input files defensively and provide clear error messages instead
  of crashing.

## Performance analysis

- Accuracy target: 90%+ correct function selection on test suites.
- JSON validity: 100% guaranteed by constrained decoding.
- Typical runtime: should process the provided test set under minutes on
  standard hardware; optimizations (batching, caching) can reduce latency.

## Challenges faced

- Mapping token-level constraints to high-level JSON schema required careful
  handling of the tokenizer edge cases (spaces, subword tokens).
- Ensuring the small model's logits were sufficient to disambiguate tokens when
  multiple representations exist.

## Testing strategy

- Unit tests for parsing and pydantic models (use `pytest`).
- Integration tests that run the full pipeline against the sample inputs in
  `data/input/` and validate `data/output/function_calling_results.json`.
- Edge cases: empty prompts, invalid JSON inputs, missing required arguments,
  extremely large numbers and special characters.

## Example usage

1. Prepare input files in `data/input/`:

```bash
cp data/input/function_calling_tests.json data/input/function_calling_tests.json
```

2. Run:

```bash
uv run python -m src --functions_definition data/input/functions_definition.json
```

3. Inspect results:

```bash
cat data/output/function_calling_results.json
```

Each element in the output array has the schema:

```json
{
  "prompt": "...",
  "name": "fn_name",
  "parameters": { /* typed args */ }
}
```

## Resources

- Project subject and instructions: `en.subject.pdf` in repository root.
- Constrained decoding and decoding algorithms: research articles on
  constrained decoding and structured generation.
- `pydantic` docs: https://docs.pydantic.dev/
- `numpy` docs: https://numpy.org/

AI usage

AI assisted with drafting documentation and examples. All generated
content was reviewed and adapted to ensure accuracy and clarity.

