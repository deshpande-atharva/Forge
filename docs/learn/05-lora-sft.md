# 05 - LoRA SFT (Supervised Fine-Tuning)

## Concept

LoRA (Low-Rank Adaptation) fine-tunes a large language model by freezing the original
weights and training small rank-decomposition matrices injected into attention layers.
This reduces trainable parameters from billions to millions while preserving most of the
base model's capabilities.

SFT (Supervised Fine-Tuning) trains the model to produce specific outputs given specific
inputs — in our case, to produce correct tool calls given user requests and tool catalogs.

## How This Code Implements It

### Formatter (`ml/training/formatter.py`)
Converts each `TrainingExample` into a 3-message chat sequence:
- **system**: formatted tool catalog listing available tools with their parameters
- **user**: the natural language request
- **assistant**: the gold-standard response (JSON tool call, clarification, or refusal)

The chat template is applied by the tokenizer (`apply_chat_template`) to match
SmolLM2-Instruct's expected format.

### Training Pipeline (`ml/training/sft.py`)
1. **Load base model**: SmolLM2-135M-Instruct in float32 (CPU-only)
2. **Apply LoRA**: inject low-rank adapters into q_proj, k_proj, v_proj, o_proj
3. **Prepare data**: format examples, apply chat template, create HF Dataset
4. **Train**: TRL SFTTrainer with `completion_only_loss=True` — loss is computed only on
   the assistant turn, not on the system/user prompts
5. **Save**: adapter weights saved as safetensors, tokenizer saved alongside

### Key Configuration
- **LoRA rank=16, alpha=32**: 2:1 alpha-to-rank ratio is a common default
- **Target modules**: all four attention projections (q, k, v, o)
- **Learning rate**: 5e-5 with linear warmup
- **Completion-only loss**: the model doesn't waste gradient on predicting the system prompt

### What Gets Saved
- LoRA adapter weights (safetensors format, ~1-2MB for 135M base)
- Tokenizer config
- Run metadata with training loss, eval loss, parameter counts, dataset hash

## Alternatives and Trade-offs

| Choice | Alternative | Why |
|--------|------------|-----|
| LoRA | Full fine-tuning | LoRA trains ~0.5% of parameters. Full fine-tuning of 135M params would work but is slower and produces a full model copy instead of a ~2MB adapter. |
| rank=16 | rank=4 or rank=64 | 16 is a reasonable middle ground. Lower ranks are faster but less expressive. The Optuna sweep (next step) will find the optimal rank. |
| All attention projections | Only q_proj + v_proj | Including k_proj and o_proj adds minimal parameters but can improve quality. The original LoRA paper only used q and v, but subsequent work shows all four helps. |
| completion_only_loss | Full sequence loss | Training on the system prompt is wasted compute — the model already knows how to process instructions. Loss masking focuses all gradient on the tool-calling behavior we want to improve. |
| SmolLM2-135M | Larger models | 135M is fast enough for rapid iteration on CPU. We validate the pipeline here, then can scale to 360M or 0.5B for final results. |

## QLoRA (LEARNING-ONLY)

QLoRA applies 4-bit quantization (via bitsandbytes) to the base model before adding LoRA
adapters. This reduces memory from ~540MB (135M × 4 bytes) to ~135MB (135M × 1 byte) for
the frozen weights. On our CPU-only setup, bitsandbytes quantization requires CUDA, so
QLoRA is documented but not executed. The config would add:
```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)
```

## Interview Questions

### Q1: Why does LoRA work — what's the theoretical motivation?
**A:** The key insight from Aghajanyan et al. (2020) and Hu et al. (2021) is that
pre-trained models have a low intrinsic dimensionality — the weight updates during
fine-tuning live in a much lower-dimensional subspace than the full parameter space.
LoRA exploits this by decomposing the weight update ΔW into two low-rank matrices:
ΔW = BA, where B is d×r and A is r×d (r << d). This means instead of training d²
parameters per layer, we train 2dr parameters. For rank=16 on a 576-dim layer, that's
18,432 vs 331,776 — a 18x reduction.

### Q2: What is completion-only loss masking and why does it matter?
**A:** In a chat-formatted training example, the input contains system instructions, user
messages, AND the assistant response. Without masking, the model computes loss on all
tokens, including the prompt. This is wasteful because: (1) the model already knows how to
encode prompts from pre-training, (2) prompt tokens dominate the sequence length (tool
catalogs are long), so most gradient goes to predicting prompt tokens rather than tool
calls. Completion-only masking sets the loss to zero for all non-assistant tokens,
focusing 100% of the gradient on learning to generate correct tool calls.

### Q3: How would you debug a LoRA training run that shows decreasing loss but no improvement in task success?
**A:** This is a common failure mode. Debugging steps: (1) **Check the loss curve
granularity** — if loss drops but plateaus above random, the model may be learning
formatting but not semantics. (2) **Inspect predictions** — is the model producing
valid JSON? Correct tool names? Right argument types? Each failure level suggests a
different issue. (3) **Check data quality** — are gold labels actually correct? Run them
through the sandbox executor. (4) **Check the chat template** — a mismatched template
means the model sees different delimiters at training vs inference, causing garbage output.
(5) **Verify completion masking** — if masking is misconfigured, loss could decrease on
prompt tokens while assistant generation degrades.
