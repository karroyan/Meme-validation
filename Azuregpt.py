import base64
from PIL import Image
from PIL.Image import Image as ImageType
from typing import List, Tuple, Optional
import uuid
import re
import json
import ast
from openai import AzureOpenAI
from mimetypes import guess_type
from runtime_config import get_env, get_required_env

class azure_gpt4o():

    def __init__(self) -> None:
        self.model_name = get_env('AZURE_OPENAI_CHAT_MODEL', 'gpt-4o')
        self.client = AzureOpenAI(
            azure_endpoint=get_required_env('AZURE_OPENAI_ENDPOINT'),
            api_key=get_required_env('AZURE_OPENAI_API_KEY'),
            api_version=get_env('AZURE_OPENAI_API_VERSION', '2024-05-01-preview')
        )

    def _local_image_to_data_url(self,img_path:str) -> str:
        mime_type, _ = guess_type(img_path)

        if mime_type is None:
            mime_type = "application/octet-stream"

        with open(img_path, "rb") as img_file:
            base64_encoded_data = base64.b64encode(img_file.read()).decode("utf-8")
        return f"data:{mime_type};base64,{base64_encoded_data}"

    def gpt4o_text(self,prompt:str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
            max_tokens=2048,
            temperature=0.7,
            top_p=0.95,
            stream=False
        )
        return response.choices[0].message.content

    def gpt4o_img_url(self,prompt:str,img_url:str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": img_url}},
                    ],
                },
            ],
            max_tokens=2048,
            temperature=0.7,
            top_p=0.95,
            stream=False
        )
        return response.choices[0].message.content

    def gpt4o_img_path(self,prompt:str,img_path:str,system_prompt:str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": self._local_image_to_data_url(img_path)},
                        },
                    ],
                },
            ],
            max_tokens=2048,
            temperature=0.7,
            top_p=0.95,
            stream=False
        )
        return response.choices[0].message.content