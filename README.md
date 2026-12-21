<div align="center">

# CallMeMaybe

### Reliable structured function calls through candidate-based constrained decoding

**Python · LLMs · Token-level scoring · Constrained generation**

</div>

---

## Overview

CallMeMaybe explores how a small language model can map natural-language requests to structured function calls without freely generating JSON.

Given a prompt and a catalogue of function definitions, the system selects likely functions, builds possible parameter combinations, and constrains token generation to the JSON candidates prepared in advance.

The central idea is to separate two concerns:

- **Semantic choice:** use the language model to rank possible functions and choose among candidate calls.
- **Structural validity:** restrict decoding to token sequences that correspond to prebuilt JSON objects.

This guarantees that the decoder returns one of its prepared JSON candidates. It does **not** guarantee that the selected function or parameter values are semantically correct.

## Pipeline

```mermaid
flowchart TD
    A["Natural-language prompt"] --> B["Function routing"]
    F["Function definitions"] --> B
    B --> C["Score function names\nwith token log-probabilities"]
    C --> D["Keep top 3 functions"]
    D --> E["Generate parameter candidates\nfrom prompt and declared types"]
    E --> G["Build JSON call candidates"]
    G --> H["Tokenize candidate strings"]
    H --> I["Constrained decoding"]
    I --> J["Choose highest-logit allowed next token"]
    J --> K["Structured JSON result"]
```

## Example

A request such as:

```text
What is the sum of 2 and 3?
```

can produce a structured call in the following format:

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

The example illustrates the output schema and intended behavior; it is not presented as a measured model result.

## Core concepts

### 1. LLM-based function routing

The router builds a prompt containing the user request and the available function names and descriptions.

For each function name, it computes a token-level score using the model's next-token logits and log probabilities. Functions are ranked by their average token score, and the current decoder keeps the top three.

This is model-based ranking rather than a fixed keyword-to-function mapping.

### 2. Candidate generation

For each selected function, the implementation builds parameter candidates from:

- quoted strings and useful words found in the prompt;
- numeric values detected in the prompt;
- boolean alternatives;
- arrays built from quoted values;
- empty objects for object-typed parameters.

The function definition supplies the parameter names and declared types. Candidate combinations are generated and bounded by configurable limits.

### 3. Candidate-based constrained decoding

Each candidate is serialized as a JSON string and encoded with the model tokenizer.

During decoding, the implementation:

1. Tracks the token prefix generated so far.
2. Removes candidates that no longer match that prefix.
3. Collects the next token IDs that would continue at least one active candidate.
4. Reads the model logits for the current context.
5. Selects the highest-logit token among the allowed next tokens.
6. Repeats until one complete candidate has been selected.

The model influences the choice, but it cannot leave the set of prebuilt candidate sequences.

<blockquote>
  **Important distinction:** the method guarantees structural membership in the candidate set, not correct function routing, accurate parameter extraction, or successful execution of the selected function.
</blockquote>

## Implementation

| Module | Responsibility |
| --- | --- |
| `src/__main__.py` | CLI entry point and orchestration |
| `src/parsing_args.py` | Input and output path arguments |
| `src/json_files.py` | JSON loading and saving |
| `src/functions.py` | Function scoring and top-N selection |
| `src/constrained_decoding.py` | Parameter candidates and constrained decoding |
| `src/process.py` | Processing prompts into function calls |
| `src/tokens.py` | Token ID and logits conversion |
| `src/parameters.py` | Earlier parameter-extraction implementation retained in the repository |

### Candidate limits

The current decoder defaults to:

| Parameter | Default |
| --- | ---: |
| `top_functions` | 3 |
| `max_candidates` | 1024 |
| `max_values_per_parameter` | 10 |

These limits bound the candidate search space. Increasing them can expand coverage but also increases the amount of candidate processing and model scoring.

## Technology stack

- **Python 3.10+**
- **NumPy** for numerical operations and logits handling
- **Pydantic** for structured data models
- **PyTorch** and **Transformers** through the model SDK
- **Hugging Face Hub** for model assets
- **uv** for dependency and environment management

### Model integration

The project uses the provided `Small_LLM_Model` wrapper from the bundled `llm_sdk` package. That wrapper loads a causal language model and exposes tokenization, decoding, and next-token logits.

The bundled SDK defaults to `Qwen/Qwen3-0.6B`. The project does not implement a separate custom Transformers inference stack.

## Getting started

### Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/)
- Dependencies declared in `pyproject.toml`
- Model access and sufficient resources for local inference

### Install

From the repository root:

```sh
uv sync
```

### Run with the default files

```sh
uv run python -m src
```

By default, the program reads:

- `data/input/functions_definition.json`
- `data/input/function_calling_tests.json`

and writes:

- `data/output/function_calling_results.json`

### Run with explicit paths

```sh
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

### Lint and type-check

```sh
make lint
```

Other Make targets:

```sh
make install
make run
make debug
make clean
```

## Input format

### Function definitions

The function catalogue is a JSON array. Each entry describes a function and its parameters:

```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {
      "a": { "type": "number" },
      "b": { "type": "number" }
    },
    "returns": { "type": "number" }
  }
]
```

### Prompts

The prompt file is also a JSON array:

```json
[
  { "prompt": "What is the sum of 2 and 3?" },
  { "prompt": "Reverse the string 'hello'" }
]
```

## Limitations and scope

The current implementation is a prototype of candidate-based constrained function calling. Its guarantees and limitations should be considered separately.

- **Candidate coverage:** the decoder cannot select a parameter value that was not generated as a candidate.
- **Heuristic extraction:** numbers, quoted strings, words, booleans, arrays, and objects are handled with simple extraction rules rather than a general semantic parser.
- **Nested objects:** object parameters currently use an empty-object candidate.
- **Boolean interpretation:** boolean candidates are based on simple word detection; substring matching can be ambiguous.
- **Structural versus semantic correctness:** a valid JSON candidate can still describe the wrong function or contain incorrect parameter values.
- **No execution layer:** the project produces a function-call description; it does not execute the selected function.
- **Performance evidence:** no benchmark or accuracy figures are published here. Runtime and task accuracy should be measured on a defined evaluation set before making quantitative claims.

## Repository structure

```text
.
├── data/
│   └── input/
│       ├── functions_definition.json
│       └── function_calling_tests.json
├── llm_sdk/
│   └── llm_sdk/
├── src/
│   ├── __main__.py
│   ├── constrained_decoding.py
│   ├── functions.py
│   ├── json_files.py
│   ├── parameters.py
│   ├── parsing_args.py
│   ├── process.py
│   └── tokens.py
├── Makefile
├── pyproject.toml
├── uv.lock
└── README.md
```

## Project context

This project was developed as part of the 42 curriculum. The repository includes the provided model SDK used for local inference. The implementation and documentation distinguish the project-specific routing and decoding logic from that supplied model wrapper.

## References

- [Python documentation](https://docs.python.org/3/)
- [NumPy documentation](https://numpy.org/doc/)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [PyTorch documentation](https://pytorch.org/docs/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [uv documentation](https://docs.astral.sh/uv/)

---

<div align="center">
  <sub>42 school project · Natural language processing · Structured generation</sub>
</div>
