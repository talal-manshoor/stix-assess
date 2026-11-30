"""Check the Qwen server is reachable, the model name is right, tokenize works, and JSON comes back."""
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.qwen_llm import QwenLLM, parse_json_output

load_dotenv()
cfg = yaml.safe_load(open("configs/llm.yaml", encoding="utf-8"))
llm = QwenLLM.from_config(cfg)

print("models served:", [m.id for m in llm.client.models.list().data])
print("configured model:", llm.model)
print("tokenize endpoint:", llm.count_tokens(text="hello world"), "tokens for 'hello world'")
out = llm.chat([{"role": "user", "content": 'Reply with only this JSON: {"ok": true}'}])
print("raw reply:", out["text"])
print("parsed:", parse_json_output(out["text"]))
print({k: v for k, v in out.items() if k != "text"})