# Copyright (c) Hello Robot, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in the root directory
# of this source tree.
#
# Some code may be adapted from other open-source works with their respective licenses. Original
# license information maybe found below, if so.

import timeit
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image
from termcolor import colored
from transformers import AutoProcessor, AutoModelForImageTextToText
import torch

class InternVLClient:
    def __init__(
        self,
        prompt: Optional[str] = None,
        model_size: str = "8B",
        max_tokens: int = 100,
        num_beams: int = 1,
        device: str = "cuda",
        quantization: Optional[str] = "int4",
        use_fast_attn: bool = False,
    ):
        """
        A simple API for InternVL3.5-VL models

        Parameters:
            quantization: we support no quatization, and bitsandbytes int4 and int8
        """
        self.system_prompt = prompt
        assert device in ["cuda", "mps"], f"Invalid device: {device}"
        assert model_size in ["1B", "2B", "4B", "8B", "14B"], f"Invalid model size: {model_size}"

        model_checkpoint = f"OpenGVLab/InternVL3_5-{model_size}-hf"

        self._device = device
        self.max_tokens = max_tokens
        self.num_beams = num_beams
        self.use_fast_attn = use_fast_attn

        model_kwargs = {"torch_dtype": "auto"}

        quantization_config = None
        if quantization is not None:
            quantization = quantization.lower()
            if quantization in ["int8", "int4"]:
                try:
                    import bitsandbytes  # noqa: F401
                    from transformers import BitsAndBytesConfig
                except ImportError:
                    raise ImportError(
                        "bitsandbytes required for int4/int8 quantization: pip install bitsandbytes"
                    )

                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=(quantization == "int4"),
                    load_in_8bit=(quantization == "int8"),
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                model_kwargs["quantization_config"] = quantization_config
            else:
                raise ValueError(f"Unknown quantization method: {quantization}")

        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config

        self.processor = AutoProcessor.from_pretrained(model_checkpoint)
        self.model = AutoModelForImageTextToText.from_pretrained(model_checkpoint, quantization_config=quantization_config)

    def _process_input(self, command):
        """
        Transform command sent from the user to the command query OpenAI GPT
        """
        user_commands = []  # type:ignore
        if isinstance(command, str):
            user_commands.append({"type": "text", "text": command})
        else:
            for c in command:
                # If this is a strungm then we assume it is a text message from the user
                if isinstance(c, str):
                    user_commands.append({"type": "text", "text": c})
                # For now, the only remaining option is image
                elif isinstance(c, Image.Image) or isinstance(c, np.ndarray):
                    if isinstance(c, np.ndarray):
                        image = Image.fromarray(c.astype(np.uint8), mode="RGB")
                    else:
                        image = c

                    user_commands.append(
                        {
                            "type": "image",
                            "image": image,
                        }
                    )
                else:
                    raise NotImplementedError("We only support text and image for now!")

        return user_commands

    def __call__(
        self,
        command: Union[str, List[Dict[str, Any]], Image.Image],
        verbose: bool = False,
    ):
        if self.system_prompt is not None:
            messages = [{"role": "system", "content": [{"type": "text", "text": self.system_prompt}]}]
        else:
            messages = []

        # Prepare the messages
        inputs = {"role": "user", "content": self._process_input(command=command)}
        messages.append(inputs)  # type:ignore

        if verbose:
            print("input", messages)

        t0 = timeit.default_timer()

        inputs = self.processor.apply_chat_template \
            (messages, padding=True, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")\
            .to(self.model.device, dtype=torch.bfloat16)

        generate_ids = self.model.generate(**inputs, max_new_tokens=self.max_tokens)

        output_text = self.processor.decode(generate_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

        t1 = timeit.default_timer()

        if verbose:
            print(f"Assistant response: {output_text}")
            print(f"Time taken: {t1 - t0:.2f}s")

        return output_text


if __name__ == "__main__":

    prompt = "Hello"
    client = InternVLClient(prompt, model_size="8B", quantization="int4") # type: ignore
    for _ in range(50):
        msg = input("Enter a message (empty to quit): ")
        if len(msg) == 0:
            break
        response = client(msg, verbose=True)
        print()
        print("-" * 80)
        print(colored("You said:", "green"), msg)
        print(colored("Response", "blue"), response)
