import json
import os
from typing import List, Dict
import math
import numpy as np
import copy
import uuid
from typing import List, Tuple
import json
import random
import os, sys
import argparse
# import tqdm
# import pandas as pd
import numpy as np
import dill as pickle
import sys
import llm_bench 
from llm_bench.llm_calls import LLMCall
# from llm_bench.util import count_tokens

LOAD_DATA_COLLECTIONS = "/opt/dlami/nvme/xiao/datasets/long_data_collections.pkl"


class CallsUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # 旧 pickle 里写的是 calls.LLMCall
        if module == "calls" and name == "LLMCall":
            return LLMCall
        return super().find_class(module, name)

def load_long_data_collections():
    if os.path.exists(LOAD_DATA_COLLECTIONS):
        with open(LOAD_DATA_COLLECTIONS, 'rb') as f:
            return CallsUnpickler(f).load() 

# with open(path, 'rb') as f:
#     llm_call = pickle.load(f)

llm_call = load_long_data_collections()

call = llm_call[0]
print(f"llm_call:{llm_call[0]} and llm_call[0].prefill:{type(llm_call[0].input)} and call.decode_tokens:{call.decode_tokens} and call.id:{call.input}")

new_llm_calls = []

for call in llm_call:
    id = call.id
    prefill_token = call.prefill_tokens
    decode_token = call.decode_tokens
    input = call.input
    prompt = input,
    output = call.output
    new_call = LLMCall(
        id = call.id,
        prefill_tokens = prefill_token,
        decode_tokens = decode_token,
        input = prompt,
        output = output
    )

    new_llm_calls.append(llm_call)


NEW_LOAD_DATA_COLLECTIONS = "/Users/lambda7xx/Desktop/datasets/new_long_data_collections.pkl"

with open(LOAD_DATA_COLLECTIONS, 'wb') as f:
    pickle.dump(new_llm_calls, f)