import sys
import time
import traceback

from llm_sdk.llm_sdk import Small_LLM_Model

from src.parsing import Parser
from src.json_files import load_json, save_json
from src.process import ProcessPrompts
from src.functions import FunctionClass
from src.parameters import ParameterClass


def main() -> None:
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
        raise Exception(f"JSON error: {error}") from error

    try:
        model = Small_LLM_Model()

        functionClass = FunctionClass(
            model=model,
            functions=functions,
        )

        parameter_extractor = ParameterClass()

        process = ProcessPrompts(
            functionClass=functionClass,
            parametersClass=parameter_extractor,
            prompts=prompts,
        )

        results = process.process_all()
    except Exception as error:
        raise Exception(f"Processing error: {error}") from error

    try:
        save_json(args.output, results)
    except Exception as error:
        raise Exception(f"Output error: {error}") from error


if __name__ == "__main__":
    start = time.time()

    try:
        main()
    except Exception:
        traceback.print_exc()

    end = time.time()
    print(f"time to run: {end - start:.2f}s")
