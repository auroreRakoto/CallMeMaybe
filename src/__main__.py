import sys
import time

from llm_sdk.llm_sdk import Small_LLM_Model

from src.constrained_decoding import ConstrainedDecoder
from src.json_files import load_json, save_json
from src.parsing_args import Parser
from src.process import ProcessPrompts


def main() -> None:
    """Run the function calling pipeline."""
    try:
        args = Parser.parse_args(sys.argv)
    except ValueError as error:
        raise ValueError(f"Argument error: {error}") from error

    try:
        functions = load_json(args.functions_definition)
        prompts = load_json(args.input)
    except OSError as error:
        raise OSError(f"File error: {error}") from error
    except Exception as error:
        raise ValueError(f"JSON error: {error}") from error

    try:
        model = Small_LLM_Model()

        decoder = ConstrainedDecoder(
            model=model,
            functions=functions,
        )

        process = ProcessPrompts(
            decoder=decoder,
            prompts=prompts,
        )

        results = process.process_all()
    except Exception as error:
        raise RuntimeError(f"Processing error: {error}") from error

    try:
        save_json(args.output, results)
    except Exception as error:
        raise RuntimeError(f"Output error: {error}") from error


if __name__ == "__main__":
    start = time.time()

    try:
        main()
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    end = time.time()
    print(f"time to run: {end - start:.2f}s")
