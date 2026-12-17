"""Call the EvalPlus generator with the decoder's explicit output budget."""

import sys

from evalplus.codegen import codegen
from evalplus.provider.hf import HuggingFaceDecoder

if __name__ == "__main__":
    model = HuggingFaceDecoder(
        name=sys.argv[1],
        dataset="mbpp",
        temperature=0.0,
        max_new_tokens=1536,
        trust_remote_code=False,
        instruction_prefix="Please provide a self-contained Python script that solves the following problem in a markdown code block:",
        response_prefix="Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:",
    )
    codegen(sys.argv[2], model, "mbpp", greedy=True, n_samples=1, resume=False)
