*This project has been created as part of the 42 curriculum by aurrakot.*

# CallMeMaybe — Function calling with constrained decoding

## Description

CallMeMaybe is a Python project that translates natural language prompts into structured function calls.

Instead of answering a prompt directly, the program outputs the function that should be called and the parameters that should be passed to it.

For example, given the prompt:

```txt
What is the sum of 2 and 3?
```

the program should produce a JSON object similar to:

```json
{
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
        "a": 2.0,
        "b": 3.0
    }
}
```

The goal of the project is to produce reliable structured output with a small language model. To do this, the project uses constrained decoding instead of asking the model to freely generate JSON.

The final output is written to:

```txt
data/output/function_calling_results.json
```

## Instructions

### Requirements

The project requires:

- Python 3.10 or later
- `uv`
- `numpy`
- `pydantic`
- `flake8`
- `mypy`
- the provided `llm_sdk` package

The provided `llm_sdk` depends on additional machine learning libraries such as:

- `torch`
- `transformers`
- `huggingface-hub`
- `accelerate`

These libraries are present because they are required by the SDK used to access the model. The project code itself does not replace the required implementation with a custom HuggingFace or Transformers pipeline. The model interaction goes through the provided `Small_LLM_Model` wrapper.

### Install dependencies

```bash
uv sync
```

### Run with default paths

```bash
uv run python -m src
```

By default, the program reads:

```txt
data/input/functions_definition.json
data/input/function_calling_tests.json
```

and writes:

```txt
data/output/function_calling_results.json
```

### Run with explicit paths

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

### Run linting and type checking

```bash
make lint
```

The `Makefile` provides the required project commands:

- `install`
- `run`
- `debug`
- `clean`
- `lint`

## Input files

The program uses two JSON input files.

### Function definitions

The function definition file contains the available functions. Each function contains a name, a description, a parameters object, and a return type.

Example:

```json
[
    {
        "name": "fn_add_numbers",
        "description": "Add two numbers together and return their sum.",
        "parameters": {
            "a": {
                "type": "number"
            },
            "b": {
                "type": "number"
            }
        },
        "returns": {
            "type": "number"
        }
    }
]
```

### Prompt tests

The prompt file contains a JSON array of natural language prompts.

Example:

```json
[
    {
        "prompt": "What is the sum of 2 and 3?"
    },
    {
        "prompt": "Reverse the string 'hello'"
    }
]
```

## Output format

The output file is a JSON array. Each object in the array contains exactly three keys:

- `prompt`: the original natural language prompt
- `name`: the selected function name
- `parameters`: the extracted function parameters

Example:

```json
[
    {
        "prompt": "What is the sum of 2 and 3?",
        "name": "fn_add_numbers",
        "parameters": {
            "a": 2.0,
            "b": 3.0
        }
    },
    {
        "prompt": "Reverse the string 'hello'",
        "name": "fn_reverse_string",
        "parameters": {
            "s": "hello"
        }
    }
]
```

The output must be valid JSON. It must not contain explanations, comments, trailing commas, or extra keys.

## Algorithm explanation

The project uses a candidate-based constrained decoding approach.

A normal language model generates one token at a time from the full vocabulary. This is unreliable when the expected output must be valid JSON with an exact schema, because the model can produce wrong keys, invalid syntax, comments, explanations, or malformed values.

This project avoids that by building valid JSON candidates before generation and then constraining token selection to those candidates.

The decoding process works as follows:

1. The program loads the function definitions and the input prompts.
2. For each prompt, the program scores the available functions using the LLM.
3. Instead of keeping only one function, the program keeps the top 3 most likely functions.
4. For each selected function, the program builds possible parameter objects based on the parameter types defined in `functions_definition.json`.
5. Each possible function call is converted into a valid JSON candidate.
6. Each candidate JSON string is encoded with the model tokenizer.
7. During generation, the decoder keeps the list of tokens already generated.
8. At each step, it finds which encoded candidates still match the current generated prefix.
9. The only allowed next tokens are the next tokens of those still-valid candidates.
10. The model logits are used to choose the best token among the allowed tokens.
11. The process continues until one complete candidate has been generated.

This means the model still influences the final choice, but it cannot generate invalid JSON. Every output returned by the constrained decoder belongs to a prebuilt valid JSON candidate.

## Function selection

The function to call is chosen using the LLM.

The program builds a routing prompt containing the user request and the available function names with their descriptions. Each function name is scored with the model by computing token-level log probabilities. The functions are then sorted by score.

The decoder keeps the top 3 function names instead of only the best one. This makes the system less fragile: if the best-scored function is wrong, the constrained decoding step can still choose a candidate from the second or third function.

This avoids using a direct keyword-to-function mapping. The choice is based on the model scores.

## Parameter extraction

Parameter candidates are built from the user prompt and from the expected parameter types in the selected function definitions.

Supported parameter types include:

- `string`
- `number`
- `integer`
- `boolean`
- `array`
- `object`

The extraction strategy is simple and generic:

- quoted text is used as a strong candidate for string parameters
- useful words from the prompt are also kept as possible string candidates
- numbers found in the prompt are used for number and integer parameters
- words such as `true`, `false`, `yes`, `no`, `oui`, and `non` are used for boolean parameters
- arrays can be built from quoted values
- objects default to an empty object when no more precise structure is available

The candidate generator does not hardcode answers for the provided examples. It uses the function definition schema and the values found in the prompt.

## Constrained decoding details

The constrained decoder does not ask the model to freely write JSON.

For each candidate, the program creates a JSON string with exactly the required output structure:

```json
{
    "prompt": "...",
    "name": "...",
    "parameters": {}
}
```

This JSON candidate is encoded into token IDs. During generation, the decoder checks which candidates are still compatible with the already generated token prefix.

For example, if the generated prefix matches only candidates starting with a specific function name, all candidates that no longer match are discarded from the active set. The next allowed tokens are taken only from the remaining active candidates.

The model logits are still used, but only over this restricted set of allowed tokens. This guarantees that the final result is one of the valid candidates.

## Design decisions

### Pydantic classes

The project uses pydantic models for classes that store structured data or perform validated processing. This follows the project requirement that classes use pydantic for validation.

### Separate modules

The implementation is split into several modules:

- `__main__.py`: program entry point
- `parsing_args.py`: command-line argument parsing
- `json_files.py`: JSON loading and saving
- `functions.py`: LLM-based function scoring and top function selection
- `constrained_decoding.py`: candidate generation and constrained decoding
- `process.py`: prompt processing pipeline
- `tokens.py`: token ID and logits conversion helpers
- `parameters.py`: earlier parameter extraction helper kept for reference or additional testing

This separation keeps the code easier to understand, test, and explain during peer review.

### Top 3 function selection

Keeping only one function made the system fragile: if the router chose the wrong function, the constrained decoder could not recover.

The current implementation keeps the top 3 functions. This increases the candidate set slightly, but improves reliability because constrained decoding can still select a valid call from more than one possible function.

### Candidate-based constrained decoding

A full JSON grammar decoder over the entire vocabulary would be more general, but also more complex. This project uses a candidate-based approach because it is easier to debug and still guarantees that the final output is valid JSON.

The limitation is that the correct answer must exist in the candidate set. Therefore, candidate generation quality is important.

## Performance analysis

The expected goals are:

- valid JSON output
- correct output schema
- reliable function selection
- reasonable runtime
- clear error handling

The constrained decoding step guarantees that the produced output is valid JSON because the decoder can only complete one of the prebuilt valid candidates.

The main performance cost comes from scoring functions and decoding candidates with the model. To keep runtime reasonable, the implementation limits:

- the number of selected functions
- the number of values per parameter
- the total number of candidates

Current default values:

```txt
top_functions = 3
max_candidates = 1024
max_values_per_parameter = 10
```

This is a compromise between reliability and speed.

If the program becomes too slow, `top_functions` can be reduced to 2. If accuracy is too low for prompts with many possible values, candidate generation can be improved or the candidate limits can be increased.

## Reliability

The project handles common errors with clear messages.

It checks for:

- missing input files
- invalid JSON files
- JSON files that do not contain an array
- prompts missing the `prompt` key
- invalid or empty function definitions
- empty candidate sets
- unexpected model output shapes
- output directory creation

The program prints clear error messages instead of exposing unreadable tracebacks to the user.

## Challenges faced

### Preventing invalid JSON

Small language models can easily generate invalid JSON when asked to write structured output freely. They may add prose, forget quotes, add extra keys, or produce malformed syntax.

This was solved by using constrained decoding over prebuilt valid JSON candidates.

### Using token-level model scores

The model works with token IDs, not directly with Python strings. The implementation therefore needs helper functions to normalize token IDs and logits returned by the SDK.

### Function routing

Choosing a function from natural language is difficult without hardcoding rules. The program solves this by scoring function names with the LLM. Keeping the top 3 functions makes the system more robust than choosing a single function immediately.

### Candidate generation

The decoder can only select candidates that were generated before decoding. If a correct parameter value is not included, constrained decoding cannot invent it later.

The current solution focuses on values that appear directly in the prompt, such as quoted strings, numbers, and useful words.

### Runtime

More candidates improve reliability but increase runtime. The implementation uses limits to avoid generating too many candidates.

## Testing strategy

The project can be tested at several levels.

### Argument parsing tests

Check that the program accepts:

```bash
uv run python -m src
```

and:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

Also check that unknown options or missing option values produce clear errors.

### JSON loading tests

Check that the program handles:

- valid JSON files
- invalid JSON files
- missing files
- files that do not contain a JSON array

### Integration tests

Run the full program on sample inputs and verify that:

- the output file is created
- the output is valid JSON
- the output is a JSON array
- every output object contains exactly `prompt`, `name`, and `parameters`
- every selected function name exists in the function definition file
- every parameter name exists in the selected function definition
- every parameter value has the expected type

### Edge cases

Useful edge cases include:

- empty strings
- large numbers
- negative numbers
- decimal numbers
- special characters
- prompts with several quoted strings
- ambiguous prompts
- missing `prompt` keys
- functions with no parameters
- functions with several parameters of the same type
- boolean prompts
- array parameters

## Example usage

Prepare the input files:

```txt
data/input/functions_definition.json
data/input/function_calling_tests.json
```

Run the program:

```bash
uv run python -m src
```

Run with explicit paths:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

Inspect the output:

```bash
cat data/output/function_calling_results.json
```

Run linting and type checking:

```bash
make lint
```

Clean temporary files:

```bash
make clean
```

## Repository structure

Expected repository structure:

```txt
.
├── README.md
├── Makefile
├── pyproject.toml
├── uv.lock
├── .gitignore
├── .flake8
├── llm_sdk/
├── src/
│   ├── __main__.py
│   ├── constrained_decoding.py
│   ├── functions.py
│   ├── json_files.py
│   ├── parameters.py
│   ├── parsing_args.py
│   ├── process.py
│   └── tokens.py
└── data/
    └── input/
        ├── functions_definition.json
        └── function_calling_tests.json
```

The `data/output/` directory should not be committed. It is generated when the program runs.

## Resources

- Project subject: `en.subject.pdf`
- Python documentation: https://docs.python.org/3/
- Python JSON documentation: https://docs.python.org/3/library/json.html
- Python pathlib documentation: https://docs.python.org/3/library/pathlib.html
- Pydantic documentation: https://docs.pydantic.dev/
- NumPy documentation: https://numpy.org/
- Constrained decoding and structured generation references:
  - articles and papers about constrained decoding
  - articles about JSON-constrained generation
  - documentation about tokenization and logits-based decoding

## AI usage

AI was used as a support tool during the project.

It helped with:

- reviewing the project structure
- improving documentation wording
- identifying fragile parts of the implementation

AI was not used as a replacement for understanding the project. All suggestions were reviewed, modified, and tested before being included. The final implementation remains the responsibility of the author.