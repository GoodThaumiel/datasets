# 四语电话摘要数据生成方案与样本

**三天 Selector 训练与验证**　[OpenCode 双卡 72 小时任务书](OpenCode_DFlash2_selector_72h.md) · [NeMo AutoModel 接入](research/selector_72h/NEMO.md) · [断电恢复](research/selector_72h/RECOVERY.md) · [参考实现与测试](research/selector_72h/)。从 A-e3 开始，比较前驱范围与验证感知权重，按剩余时间安排联合续训和严格 greedy 实服对照。执行本轮只用这一入口。

**256 通试验后离线复核**　[OpenCode 首拒统计勘误、selector 净贡献与 OFF 训练优先级](OpenCode_DFlash2_selector_audit.md) · [CPU 复算代码与单测](research/selector_audit/)。只读处理已有重放记录，不调用模型、不启动训练。

**隐式规划蒸馏预检**　[OpenCode 四语 256 通教师配对与 DFlash2 梯度检查](OpenCode_DFlash2_plan_256.md) · [参考代码和配置](research/plan_256/)。仅执行本任务书，复用训练侧电话，检查开思考教师能否帮助预测关思考摘要。权重更新为零，不启动正式训练或扩量。

**v4 试验完成后复核**　[OpenCode P0 推理一致性、统计勘误与 EQ 事实审计](OpenCode_v4_P0_audit.md) 适用于已有部分试验结果的内部环境。只执行该文件，复用现有样本，限定两卡探针和事实标注，不补量或训练。

**v4 小规模试验**　[OpenCode 四语 2,400 条生成与评测任务书](OpenCode_v4_pilot_2400.md) 是独立入口。用 Qwen 与 DeepSeek 做同母本改写和扩写，加入 v3 同期对照，比较冻结 Target 的摘要分布及已有 A-e3 的接受表现。只执行该文件，完成后停止，不启动训练或 4 万条生产。

[OpenCode 全 Qwen 执行任务书](OpenCode_Draft_Data_40K.md) · [40K 生成配置](config/qwen_40k.json)

任务书覆盖真实数据切分、防泄漏、对话生成、质量抽检、自然结束摘要和两种 MAL 评测模式。目标为阿拉伯语、英语、西班牙语、葡萄牙语各 10,000 条合格训练样本。

在内部项目中将任务书和配置交给 OpenCode，按文档设置 `QWEN_HOST`。仅在需要加载本地权重时设置 `QWEN_MODEL_PATH`。真实语料、产品系统指令和服务凭据需从授权环境读取。下方 100 条样本仅供离线对照，不计入 40K 训练集或真实评测集。

[OpenCode 推理排查与 DFlash2 A/B/C 训练任务书](OpenCode_DFlash2_ABC.md) 适用于已有 v3 数据和权重的内部环境。三组统一用 block8 训练，比较纯真实、纯合成和各半混合。纯合成 B 组另与已有 block16 的 v3 做同步数对照。

已有 A/B/C 训练结果时，请直接执行 [OpenCode 补充复核与合成验证集交叉评测](OpenCode_ABC_audit.md)。复算已有真实评测，补齐 A、B、C 和历史 v3 在 4,001 条合成验证样本上的 forced 与 natural 对照。仅补跑合成验证请求，不启动训练，正式 Test 继续封存。

已完成交叉评测时，请只执行 [OpenCode 只读勘误与离线复算](OpenCode_offline_corrections.md)。这一步使用已有记录，统一正文长度口径、核对来源组、按相同并发复算交互差，不发起新的推理或训练。

## Multilingual telephone dialogue samples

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
