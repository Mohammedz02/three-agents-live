"""Connection to the hosted model. Every provider here speaks the OpenAI chat format."""
import os
import time

from dotenv import load_dotenv
from openai import APIConnectionError, BadRequestError, InternalServerError, OpenAI, RateLimitError

load_dotenv()

PROVIDERS = {  # name: (base URL, default model)
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash"),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
    "openai": ("https://api.openai.com/v1", ""),
    "custom": ("", ""),
}


class LLM:
    key = 0  # index of the key in use, shared by every run of this server

    def __init__(self):
        self.provider = os.getenv("PROVIDER", "gemini").strip().lower()
        if self.provider not in PROVIDERS:
            raise RuntimeError(f"Unknown PROVIDER '{self.provider}'. Use: {', '.join(PROVIDERS)}.")
        url, model = PROVIDERS[self.provider]
        url = os.getenv("BASE_URL", "").strip() or url
        self.model = os.getenv("MODEL", "").strip() or model
        keys = [k.strip() for k in os.getenv("API_KEY", "").split(",") if k.strip()]
        if not keys or keys[0].startswith("paste-"):
            raise RuntimeError("No API key. Copy .env.example to .env, put your key in API_KEY, then restart.")
        if not self.model or not url:
            raise RuntimeError("Set MODEL (and BASE_URL for a custom provider) in .env, then restart.")
        # Several keys, separated by commas: when one reaches its quota, the next one is used.
        self.clients = [OpenAI(base_url=url, api_key=k, timeout=90, max_retries=0) for k in keys]
        LLM.key %= len(self.clients)

    def chat(self, messages, on_wait, **options):
        """One model call. Waits and retries when the free quota or the network gets in the way."""
        tried, attempt = 1, 0  # switching to another key does not count as an attempt
        while attempt < 5:
            try:
                reply = self.clients[LLM.key].chat.completions.create(model=self.model, messages=messages, **options)
                if reply.choices:
                    return reply.choices[0].message
                raise RuntimeError("The model returned an empty answer.")
            except RateLimitError as error:
                if tried < len(self.clients):
                    tried += 1
                    old, LLM.key = LLM.key, (LLM.key + 1) % len(self.clients)
                    on_wait(f"Quota reached on key {old + 1}, switching to key {LLM.key + 1}")
                    continue
                if attempt == 4:
                    raise RuntimeError("The provider's quota is used up. Wait, or change provider in .env.") from error
                try:
                    delay = float(error.response.headers.get("retry-after", ""))
                except ValueError:
                    delay = 5 * 2**attempt
                if delay > 90:
                    raise RuntimeError(f"Quota used up: the provider asks to wait {delay:.0f} s.") from error
                on_wait(f"Rate limit reached, waiting {delay:.0f} s")
                time.sleep(delay + 0.5)
            except (APIConnectionError, InternalServerError):
                if attempt >= 2:
                    raise
                on_wait("The API did not answer, trying again")
                time.sleep(2 * (attempt + 1))
            except BadRequestError as error:
                # Some models occasionally write a malformed tool call; asking again usually fixes it.
                if "tool" not in str(error).lower() or attempt >= 2:
                    raise
                on_wait("Malformed tool call, asking again")
            attempt += 1
