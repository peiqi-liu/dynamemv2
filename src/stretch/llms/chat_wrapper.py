# Copyright (c) Hello Robot, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in the root directory
# of this source tree.
#
# Some code may be adapted from other open-source works with their respective licenses. Original
# license information maybe found below, if so.

import os
import tempfile
import timeit
from typing import Any

from termcolor import colored
from stretch.llms import AbstractLLMClient, AbstractPromptBuilder


class LLMChatWrapper:
    """Simple class that will get user information and return prompts."""

    def __init__(
        self,
        llm_client: AbstractLLMClient,
        prompt: AbstractPromptBuilder,
        voice: bool = False,
        max_audio_duration: int = 10,
        silence_limit: int = 2,
    ):
        self.voice = False
        self.llm_client = llm_client
        self.prompt = prompt
        self.max_audio_duration = max_audio_duration
        self.silence_limit = silence_limit

    def query(self, verbose: bool = False) -> Any:
        print("-" * 80)
        input_text = input(colored("You: ", "green"))
        print("-" * 80)

        if len(input_text) == 0:
            return None

        # Get the response and time it
        t0 = timeit.default_timer()
        assistant_response = self.llm_client(input_text)
        t1 = timeit.default_timer()

        response = self.prompt.parse_response(assistant_response)

        if verbose:
            # Decode and print the result
            print(colored("Response:", "blue"), response)
            print("-" * 80)
            print("Time taken:", t1 - t0)
            print("-" * 80)

        return response

    def say(self, text: str) -> None:
        print("-" * 80)
        print(colored("Robot:", "blue"), text)
        print("-" * 80)
