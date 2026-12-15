# Multilingual telephone dialogue samples

[Download the 100 synthetic drafts](samples/raw_100_drafts.jsonl) · [SHA-256](samples/SHA256SUMS)

这批数据用于检查四语电话对话的生成风格和长度控制。每种语言基于一条脱敏样例扩展，样本之间可能共享业务背景。请把它们作为合成对照，独立评测应另外选择真实、同源隔离的请求。

| Language | Drafts | Within assigned interval | 1,900–2,100 tokens | Observed range |
|---|---:|---:|---:|---:|
| Arabic (ar) | 25 | 25 | 18 | 1,364–2,093 |
| English (en) | 25 | 13 | 5 | 1,429–2,416 |
| Spanish (es) | 25 | 6 | 6 | 1,419–3,097 |
| Portuguese (pt) | 25 | 4 | 3 | 1,269–2,685 |
| Total | 100 | 48 | 32 | 1,269–3,097 |

Each line is one UTF-8 JSON object. The conversations were generated with Codex using GPT-6.1 Sol. Some early drafts received length corrections. The correction policy changed during the run, so the table should not be used to rank languages. Names, contact details and events in the dialogues are synthetic. Treat them as fictional.

- `id`, `language`, `scene`, `sub_scene` identify the example and its intended scenario. Scenario labels are in Chinese.
- `dialogue` contains the entire conversation. `User:` and `Assistant:` mark speakers inside the transcript. Keep them inside one input when building a summarization request.
- `strategy` describes the intended generation method. A creates a new scenario, B expands a source, C reconstructs a shorter event and D creates a variation. These are planning labels.
- `variable_tokens` counts one leading newline followed by the transcript, encoded with the Qwen3.5-35B-A3B tokenizer and no automatic special tokens. Recompute with your deployment tokenizer before use.
- `bucket`, `lower` and `upper` describe the requested interval, inclusive. `length_in_requested_bucket` records whether the stored text met that interval. `raw_generator` identifies the generator.

The export contains only the generated dialogues and selected metadata. Supply the appropriate system instructions and request wrapper locally. No original calls, system prompts, model answers or training traces are included.

To select the 32 examples in the target range, use the measured length.

```python
import json
from pathlib import Path

path = Path("samples/raw_100_drafts.jsonl")
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
target = [row for row in rows if 1900 <= row["variable_tokens"] <= 2100]
assert len(rows) == 100 and len(target) == 32
```
