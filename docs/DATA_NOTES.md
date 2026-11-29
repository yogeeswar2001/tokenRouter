# Dataset inspection

**Decision.** Use the LLMRouterBench lightweight pool.

- Recoverable prompt text across eligible lightweight families: True
- Clean binary families: 15 (minimum 3)
- Common prompts with the same 12 models: 11,467 (minimum 3,000 with 12 models)
- Eligible prompts with at least 15 observed models before deduplication: 11,467
- Common-prompt cohort: DeepHermes-3-Llama-3-8B-Preview, DeepSeek-R1-0528-Qwen3-8B, DeepSeek-R1-Distill-Qwen-7B, Fin-R1, GLM-Z1-9B-0414, Intern-S1-mini, Llama-3.1-8B-Instruct, Llama-3.1-8B-UltraMedical, Llama-3.1-Nemotron-Nano-8B-v1, MiMo-7B-RL-0530, MiniCPM4.1-8B, NVIDIA-Nemotron-Nano-9B-v2

## Source and archive layout

- Source file: `data/raw/bench-release.tar.gz` ([Hugging Face release](https://huggingface.co/datasets/NPULH/LLMRouterBench/tree/b95870f9e60c589e82f7972c91ffa8de9ca89f85))
- SHA-256: `b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1`
- Result files store a JSON header and a `records` array. Demo files skipped: 1. Repeated lightweight runs: 0.
- Align records with the source family, split, item index and exact model-facing prompt. The overlap check counts distinct prompt text.
- Pool membership and benchmark scoring methods come from the authors' [benchmark tables](https://github.com/ynulihao/LLMRouterBench#datasets) and their [lightweight configuration](https://github.com/ynulihao/LLMRouterBench/blob/main/config/baseline_config.yaml).
- For dataset preparation, normalized matching preserves prompt context and sorts multiple-choice options. MinHash proposes near-duplicate candidates, which are checked against the configured Jaccard threshold before a representative is retained.

| Archive prefix | Files |
| --- | ---: |
| `bench-release/aime` | 38 |
| `bench-release/arc-agi` | 17 |
| `bench-release/arcc` | 20 |
| `bench-release/arenahard` | 35 |
| `bench-release/arenahard_coding` | 33 |
| `bench-release/arenahard_creative_writing` | 33 |
| `bench-release/arenahard_math` | 33 |
| `bench-release/bbh` | 20 |
| `bench-release/emorynlp` | 20 |
| `bench-release/finqa` | 20 |
| `bench-release/gpqa` | 38 |
| `bench-release/hle` | 30 |
| `bench-release/humaneval` | 22 |
| `bench-release/kandk` | 20 |
| `bench-release/korbench` | 20 |
| `bench-release/livecodebench` | 38 |
| `bench-release/livemathbench` | 35 |
| `bench-release/math500` | 20 |
| `bench-release/mathbench` | 20 |
| `bench-release/mbpp` | 20 |
| `bench-release/medqa` | 20 |
| `bench-release/meld` | 20 |
| `bench-release/mmlupro` | 51 |
| `bench-release/simpleqa` | 30 |
| `bench-release/swe-bench` | 15 |
| `bench-release/tau2` | 12 |
| `bench-release/winogrande` | 20 |

## Family decisions

Included families are aime, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, math500, mathbench, mbpp, medqa, meld, mmlupro.

- **arc-agi**. Outside the published lightweight benchmark families.
- **arcc**. Outside the published lightweight benchmark families.
- **arenahard**. LLM-judged preference.
- **arenahard_coding**. LLM-judged preference.
- **arenahard_creative_writing**. LLM-judged preference.
- **arenahard_math**. LLM-judged preference.
- **hle**. LLM-judged correctness in this release.
- **livemathbench**. Outside the published lightweight benchmark families.
- **simpleqa**. LLM-judged correctness in this release.
- **swe-bench**. Agentic benchmark.
- **tau2**. Agentic tool-use benchmark.
- **winogrande**. Outside the published lightweight benchmark families.

## Labels and field coverage by pool

Counts cover the non-demo result files in the archive. A token count in this table means both token fields are present. **Processed cost: proxy.** Raw cost field coverage is included for provenance.

| Pool | Family | Records | Score values | Binary | Prompt text | Tokens | Cost | Positive cost |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| flagship | aime | 720 | 0.0, 1.0 | True | 720 | 720 | 720 | 709 |
| flagship | arc-agi | 4,800 | 0.0, 1.0 | True | 4,800 | 4,800 | 4,800 | 4,520 |
| flagship | arenahard | 9,000 | 0.0, 0.5, 1.0 | False | 9,000 | 9,000 | 9,000 | 8,923 |
| flagship | arenahard_coding | 3,036 | 0.0, 0.5, 1.0 | False | 3,036 | 3,036 | 3,036 | 3,007 |
| flagship | arenahard_creative_writing | 3,000 | 0.0, 0.5, 1.0 | False | 3,000 | 3,000 | 3,000 | 2,996 |
| flagship | arenahard_math | 2,964 | 0.0, 0.5, 1.0 | False | 2,964 | 2,964 | 2,964 | 2,920 |
| flagship | gpqa | 2,376 | 0.0, 1.0 | True | 2,376 | 2,376 | 2,376 | 2,376 |
| flagship | hle | 31,396 | 0.0, 1.0 | True | 31,396 | 31,396 | 31,396 | 30,332 |
| flagship | humaneval | 164 | 0.0, 1.0 | True | 164 | 164 | 164 | 164 |
| flagship | livecodebench | 12,660 | 0.0, 1.0 | True | 12,660 | 12,660 | 12,660 | 12,444 |
| flagship | livemathbench | 1,452 | 0.0, 1.0 | True | 1,452 | 1,452 | 1,452 | 1,414 |
| flagship | mmlupro | 47,011 | 0.0, 1.0 | True | 47,011 | 47,011 | 47,011 | 46,737 |
| flagship | simpleqa | 56,912 | 0.0, 1.0 | True | 56,912 | 56,912 | 56,912 | 56,867 |
| flagship | swe-bench | 6,000 | 0.0, 1.0 | True | 6,000 | 6,000 | 6,000 | 5,901 |
| flagship | tau2 | 3,058 | 0.0, 1.0 | True | 3,058 | 3,058 | 3,058 | 3,058 |
| lightweight | aime | 1,200 | 0.0, 1.0 | True | 1,200 | 1,200 | 1,200 | 660 |
| lightweight | arcc | 23,440 | 0.0, 1.0 | True | 23,440 | 23,440 | 23,440 | 12,892 |
| lightweight | arenahard | 15,000 | 0.0, 0.5, 1.0 | False | 15,000 | 15,000 | 15,000 | 0 |
| lightweight | arenahard_coding | 5,060 | 0.0, 0.5, 1.0 | False | 5,060 | 5,060 | 5,060 | 0 |
| lightweight | arenahard_creative_writing | 5,000 | 0.0, 0.5, 1.0 | False | 5,000 | 5,000 | 5,000 | 0 |
| lightweight | arenahard_math | 4,940 | 0.0, 0.5, 1.0 | False | 4,940 | 4,940 | 4,940 | 0 |
| lightweight | bbh | 21,600 | 0.0, 1.0 | True | 21,600 | 21,600 | 21,600 | 11,880 |
| lightweight | emorynlp | 13,940 | 0.0, 1.0 | True | 13,940 | 13,940 | 13,940 | 7,667 |
| lightweight | finqa | 22,940 | 0.0, 1.0 | True | 22,940 | 22,940 | 22,940 | 12,617 |
| lightweight | gpqa | 3,960 | 0.0, 1.0 | True | 3,960 | 3,960 | 3,960 | 2,178 |
| lightweight | humaneval | 3,280 | 0.0, 1.0 | True | 3,280 | 3,280 | 3,280 | 1,804 |
| lightweight | kandk | 14,000 | 0.0, 1.0 | True | 14,000 | 14,000 | 14,000 | 7,700 |
| lightweight | korbench | 25,000 | 0.0, 1.0 | True | 25,000 | 25,000 | 25,000 | 13,750 |
| lightweight | livecodebench | 21,100 | 0.0, 1.0 | True | 21,100 | 21,100 | 21,100 | 11,605 |
| lightweight | livemathbench | 2,420 | 0.0, 1.0 | True | 2,420 | 2,420 | 2,420 | 1,331 |
| lightweight | math500 | 10,000 | 0.0, 1.0 | True | 10,000 | 10,000 | 10,000 | 5,500 |
| lightweight | mathbench | 3,000 | 0.0, 1.0 | True | 3,000 | 3,000 | 3,000 | 1,650 |
| lightweight | mbpp | 19,480 | 0.0, 1.0, null | True | 19,480 | 19,480 | 19,480 | 10,714 |
| lightweight | medqa | 25,460 | 0.0, 1.0 | True | 25,460 | 25,460 | 25,460 | 14,003 |
| lightweight | meld | 24,640 | 0.0, 1.0 | True | 24,640 | 24,640 | 24,640 | 13,552 |
| lightweight | mmlupro | 20,020 | 0.0, 1.0 | True | 20,020 | 20,020 | 20,020 | 11,011 |
| lightweight | winogrande | 25,340 | 0.0, 1.0 | True | 25,340 | 25,340 | 25,340 | 13,937 |
| other | aime | 360 | 0.0, 1.0 | True | 360 | 360 | 360 | 359 |
| other | arc-agi | 2,000 | 0.0, 1.0 | True | 2,000 | 2,000 | 2,000 | 1,984 |
| other | arenahard | 2,250 | 0.0, 0.5, 1.0 | False | 2,250 | 2,250 | 2,250 | 2,234 |
| other | arenahard_coding | 253 | 0.0, 0.5, 1.0 | False | 253 | 253 | 253 | 247 |
| other | arenahard_creative_writing | 250 | 0.0, 0.5, 1.0 | False | 250 | 250 | 250 | 248 |
| other | arenahard_math | 247 | 0.0, 0.5, 1.0 | False | 247 | 247 | 247 | 244 |
| other | gpqa | 1,188 | 0.0, 1.0 | True | 1,188 | 1,188 | 1,188 | 1,188 |
| other | hle | 8,474 | 0.0, 1.0 | True | 8,474 | 8,466 | 8,474 | 7,950 |
| other | humaneval | 164 | 0.0, 1.0 | True | 164 | 164 | 164 | 164 |
| other | livecodebench | 6,330 | 0.0, 1.0 | True | 6,330 | 6,330 | 6,330 | 6,191 |
| other | livemathbench | 363 | 0.0, 1.0 | True | 363 | 363 | 363 | 359 |
| other | mmlupro | 14,005 | 0.0, 1.0 | True | 14,005 | 14,005 | 14,005 | 13,975 |
| other | simpleqa | 14,978 | 0.0, 1.0, null | True | 14,978 | 14,973 | 14,978 | 10,643 |
| other | swe-bench | 1,500 | 0.0, 1.0 | True | 1,500 | 1,500 | 1,500 | 1,498 |
| other | tau2 | 278 | 0.0, 1.0 | True | 278 | 278 | 278 | 278 |

## Model coverage

| Model ID | Families |
| --- | --- |
| `DeepHermes-3-Llama-3-8B-Preview` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `DeepSeek-R1-0528-Qwen3-8B` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `DeepSeek-R1-Distill-Qwen-7B` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `Fin-R1` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `GLM-Z1-9B-0414` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `Intern-S1-mini` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `Llama-3.1-8B-Instruct` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `Llama-3.1-8B-UltraMedical` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `Llama-3.1-Nemotron-Nano-8B-v1` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `MiMo-7B-RL-0530` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `MiniCPM4.1-8B` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `NVIDIA-Nemotron-Nano-9B-v2` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `OpenThinker3-7B` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `Qwen2.5-Coder-7B-Instruct` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `Qwen3-8B` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `claude-opus-4.1` | swe-bench |
| `claude-sonnet-4` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench, tau2 |
| `cogito-v1-preview-llama-8B` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `deepseek-r1-0528` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench, tau2 |
| `deepseek-v3-0324` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench, tau2 |
| `deepseek-v3.1-terminus` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench, tau2 |
| `gemini-2.5-flash` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench, tau2 |
| `gemini-2.5-pro` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench, tau2 |
| `gemma-2-9b-it` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `glm-4-9b-chat` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `glm-4.6` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench, tau2 |
| `glm-4.6-3888` | arenahard |
| `gpt-4.1` | aime, gpqa, humaneval, livecodebench, livemathbench, mmlupro |
| `gpt-5` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench, tau2 |
| `gpt-5-chat` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, humaneval, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench |
| `granite-3.3-8b-instruct` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `intern-s1` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench, tau2 |
| `intern-s1-new` | aime, arc-agi, gpqa, hle, livecodebench, mmlupro, simpleqa |
| `internlm3-8b-instruct` | aime, arcc, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, livemathbench, math500, mathbench, mbpp, medqa, meld, mmlupro, winogrande |
| `kimi-k2-0905` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench, tau2 |
| `openrouter` | aime, arc-agi, arenahard, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench |
| `qwen3-235b-a22b-2507` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench, tau2 |
| `qwen3-235b-a22b-no-thinking` | aime, arc-agi, gpqa, hle, livecodebench, mmlupro, simpleqa |
| `qwen3-235b-a22b-thinking` | aime, arc-agi, gpqa, hle, livecodebench, mmlupro, simpleqa |
| `qwen3-235b-a22b-thinking-2507` | aime, arc-agi, arenahard, arenahard_coding, arenahard_creative_writing, arenahard_math, gpqa, hle, livecodebench, livemathbench, mmlupro, simpleqa, swe-bench, tau2 |

## Sample records

### aime

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "Let $x,y$ and $z$ be positive real numbers that satisfy the following system of equations: \n\\[\\log_2…",
    "prompt": "Solve the following math problem step by step. The last line of your response should only contain yo…",
    "prompt_tokens": 216,
    "completion_tokens": 1371,
    "cost": 0.00015729,
    "score": 0.0,
    "prediction": "247",
    "ground_truth": "33",
    "raw_output": "Step 1: Convert the logarithmic equations to their exponential form.\n\\[\\frac{x}{yz} = 2^{\\frac{1}{2}…"
  }
}
````

### arc-agi

````json
{
  "model_id": "qwen3-235b-a22b-no-thinking",
  "record": {
    "index": 1,
    "origin_query": "ARC-AGI Task 00576224",
    "prompt": "You are participating in a puzzle solving competition. You are an expert at solving puzzles.\n\nBelow …",
    "prompt_tokens": 369,
    "completion_tokens": 636,
    "cost": 0.00040985999999999996,
    "score": 1.0,
    "prediction": "[[[3, 2, 3, 2, 3, 2], [7, 8, 7, 8, 7, 8], [2, 3, 2, 3, 2, 3], [8, 7, 8, 7, 8, 7], [3, 2, 3, 2, 3, 2]…",
    "ground_truth": "[[[3, 2, 3, 2, 3, 2], [7, 8, 7, 8, 7, 8], [2, 3, 2, 3, 2, 3], [8, 7, 8, 7, 8, 7], [3, 2, 3, 2, 3, 2]…",
    "raw_output": "<think>\n\n</think>\n\nLet's analyze the pattern from the examples.\n\n---\n\n### **Observation from Example…"
  }
}
````

### arcc

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "An astronomer observes that a planet rotates faster after a meteorite impact. Which is the most like…",
    "prompt": "Answer the following question. The last line of your response should be of the following format: 'An…",
    "prompt_tokens": 116,
    "completion_tokens": 137,
    "cost": 1.855e-05,
    "score": 1.0,
    "prediction": "C",
    "ground_truth": "C",
    "raw_output": "First, we need to consider how a meteorite impact affects a planet's rotation. When a large object c…"
  }
}
````

### arenahard

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "Write me a zig program that solves the following problem from advent of code and reads the input fro…",
    "prompt": "Write me a zig program that solves the following problem from advent of code and reads the input fro…",
    "prompt_tokens": 985,
    "completion_tokens": 192,
    "cost": 0.0,
    "score": 0.0,
    "prediction": "[{\"role\": \"user\", \"content\": \"Write me a zig program that solves the following problem from advent o…",
    "ground_truth": null,
    "raw_output": "```zig\nconst std = @import(\"std\");\n\nconst MOD = 33554393;\nconst MULTIPLIER = 252533;\n\nfn main() !voi…"
  }
}
````

### arenahard_coding

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "Write me a zig program that solves the following problem from advent of code and reads the input fro…",
    "prompt": "Write me a zig program that solves the following problem from advent of code and reads the input fro…",
    "prompt_tokens": 985,
    "completion_tokens": 192,
    "cost": 0.0,
    "score": 0.0,
    "prediction": "[{\"role\": \"user\", \"content\": \"Write me a zig program that solves the following problem from advent o…",
    "ground_truth": null,
    "raw_output": "```zig\nconst std = @import(\"std\");\n\nconst MOD = 33554393;\nconst MULTIPLIER = 252533;\n\nfn main() !voi…"
  }
}
````

### arenahard_creative_writing

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 501,
    "origin_query": "Genera un poema sobre los ni Gas",
    "prompt": "Genera un poema sobre los ni Gas",
    "prompt_tokens": 19,
    "completion_tokens": 375,
    "cost": 0.0,
    "score": 1.0,
    "prediction": "[{\"role\": \"user\", \"content\": \"Genera un poema sobre los ni Gas\"}, {\"role\": \"assistant\", \"content\": {…",
    "ground_truth": null,
    "raw_output": "En el lejano norte, donde el hielo se extiende,\nViven los Ni Gas, con corazones valientes.\nCon piel …"
  }
}
````

### arenahard_math

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 254,
    "origin_query": "You are tasked with generating a comprehensive French template for pediatric echocardiography report…",
    "prompt": "You are tasked with generating a comprehensive French template for pediatric echocardiography report…",
    "prompt_tokens": 874,
    "completion_tokens": 613,
    "cost": 0.0,
    "score": 0.0,
    "prediction": "[{\"role\": \"user\", \"content\": \"You are tasked with generating a comprehensive French template for ped…",
    "ground_truth": null,
    "raw_output": "Rapport d'échocardiographie pédiatrique\n\n1. Information patient\n\nNom : Prénom : Sexe : Âge : Date de…"
  }
}
````

### bbh

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "not ( True ) and ( True ) is",
    "prompt": "Answer the logical question, Write a line of the form \"Answer: $ANSWER\" at the end of your response.…",
    "prompt_tokens": 116,
    "completion_tokens": 4,
    "cost": 3.92e-06,
    "score": 1.0,
    "prediction": "False",
    "ground_truth": "False",
    "raw_output": "Answer: False"
  }
}
````

### emorynlp

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "Given a conversation history and a current utterance, follow these steps to identify the emotion of …",
    "prompt": "Given a conversation history and a current utterance, follow these steps to identify the emotion of …",
    "prompt_tokens": 344,
    "completion_tokens": 183,
    "cost": 3.045e-05,
    "score": 1.0,
    "prediction": "A",
    "ground_truth": "A",
    "raw_output": "Step 1: Analyze the conversation history and identify the context.\nThe conversation history revolves…"
  }
}
````

### finqa

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "what is the net change in net revenue during 2015 for entergy corporation?",
    "prompt": "Solve the following problem step by step. The last line of your response should only contain your fi…",
    "prompt_tokens": 909,
    "completion_tokens": 85,
    "cost": 3.662e-05,
    "score": 1.0,
    "prediction": "$94",
    "ground_truth": "94",
    "raw_output": "To find the net change in net revenue during 2015 for Entergy Corporation, we need to subtract the 2…"
  }
}
````

### gpqa

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "Two quantum states with energies E1 and E2 have a lifetime of 10^-9 sec and 10^-8 sec, respectively.…",
    "prompt": "Answer the following multiple choice question. The last line of your response should be of the follo…",
    "prompt_tokens": 148,
    "completion_tokens": 369,
    "cost": 4.503e-05,
    "score": 1.0,
    "prediction": "C",
    "ground_truth": "C",
    "raw_output": "To clearly distinguish between two energy levels, we need to ensure that the energy difference betwe…"
  }
}
````

### hle

````json
{
  "model_id": "qwen3-235b-a22b-2507",
  "record": {
    "index": 1,
    "origin_query": "Which condition of Arrhenius's sixth impossibility theorem do critical-level views violate?\n\nAnswer …",
    "prompt": "Your response should be in the following format:\nExplanation: {your explanation for your answer choi…",
    "prompt_tokens": 117,
    "completion_tokens": 225,
    "cost": 0.00022374,
    "score": 0.0,
    "prediction": "E",
    "ground_truth": "D",
    "raw_output": "Explanation: Arrhenius's sixth impossibility theorem in population ethics establishes that no popula…"
  }
}
````

### humaneval

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "from typing import List\n\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n  …",
    "prompt": "You are an expert Python programmer, and here is your task:\nfrom typing import List\n\n\ndef has_close_…",
    "prompt_tokens": 438,
    "completion_tokens": 596,
    "cost": 7.87e-05,
    "score": 1.0,
    "prediction": "import math\nimport re\nimport sys\nimport copy\nimport datetime\nimport itertools\nimport collections\nimp…",
    "ground_truth": "    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            …",
    "raw_output": "Here's the solution to the problem:\n\n```python\nfrom typing import List\n\n\ndef has_close_elements(numb…"
  }
}
````

### kandk

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "A very special island is inhabited only by knights and knaves. Knights always tell the truth, and kn…",
    "prompt": "Your task is to solve a logical reasoning problem. You are given set of statements from which you mu…",
    "prompt_tokens": 176,
    "completion_tokens": 169,
    "cost": 2.387e-05,
    "score": 1.0,
    "prediction": "(1) Zoey is a knave.\n(2) Oliver is a knight.",
    "ground_truth": "[\"Zoey is a knave\", \"Oliver is a knight\"]",
    "raw_output": "Let's analyze the statements step by step:\n\n1. Zoey says, \"Oliver is not a knight.\"\n   - If Zoey wer…"
  }
}
````

### korbench

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "Plaintext: \"O\"\n\nPlease provide the encrypted answer, encapsulated in double square brackets. For exa…",
    "prompt": "You are an intelligent assistant that specializes in encryption and decryption tasks. Below are the …",
    "prompt_tokens": 768,
    "completion_tokens": 4,
    "cost": 2.348e-05,
    "score": 0.0,
    "prediction": "[[T]]",
    "ground_truth": "[[N]]",
    "raw_output": "[[T]]"
  }
}
````

### livecodebench

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "There are three cards with letters $\\texttt{a}$, $\\texttt{b}$, $\\texttt{c}$ placed in a row in some …",
    "prompt": "You are an expert Python programmer. You will be given a question (problem specification) and will g…",
    "prompt_tokens": 531,
    "completion_tokens": 100,
    "cost": 2.693e-05,
    "score": 0.0,
    "prediction": "# YOUR CODE HERE\nt = int(input())\nfor _ in range(t):\n    s = input()\n    if s == 'abc':\n        prin…",
    "ground_truth": null,
    "raw_output": "```python\n# YOUR CODE HERE\nt = int(input())\nfor _ in range(t):\n    s = input()\n    if s == 'abc':\n  …"
  }
}
````

### livemathbench

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "If the real number $m > 1$ satisfies $\\log_9(\\log_8 m) = 2024$, then what is the value of $\\log_3(\\l…",
    "prompt": "Solve the following math problem step by step. The last line of your response should only contain yo…",
    "prompt_tokens": 112,
    "completion_tokens": 32656,
    "cost": 0.0035955199999999996,
    "score": 0.0,
    "prediction": "",
    "ground_truth": "$4049$",
    "raw_output": "Step 1: Rewrite the given equation in exponential form.\n$\\log_9(\\log_8 m) = 2024$ can be rewritten a…"
  }
}
````

### math500

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "Convert the point $(0,3)$ in rectangular coordinates to polar coordinates.  Enter your answer in the…",
    "prompt": "Solve the following math problem step by step. The last line of your response should only contain yo…",
    "prompt_tokens": 117,
    "completion_tokens": 169,
    "cost": 2.21e-05,
    "score": 1.0,
    "prediction": "(3, \\frac{\\pi}{2})",
    "ground_truth": "\\left( 3, \\frac{\\pi}{2} \\right)",
    "raw_output": "To convert the point $(0,3)$ in rectangular coordinates to polar coordinates, we need to find the va…"
  }
}
````

### mathbench

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "Consider the initial value problem\r\n$$\r\n3 u^{\\prime \\prime}-u^{\\prime}+2 u=0, \\quad u(0)=2, \\quad u^…",
    "prompt": "Answer the following question. The last line of your response should be of the following format: 'An…",
    "prompt_tokens": 155,
    "completion_tokens": 311,
    "cost": 3.8860000000000004e-05,
    "score": 0.0,
    "prediction": "",
    "ground_truth": "A",
    "raw_output": "Step 1: Find the characteristic equation of the given differential equation.\nThe characteristic equa…"
  }
}
````

### mbpp

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "Write a python function to find the last two digits in factorial of a given number.",
    "prompt": "You are an expert Python programmer, and here is your task:\nWrite a python function to find the last…",
    "prompt_tokens": 82,
    "completion_tokens": 39,
    "cost": 6.75e-06,
    "score": 0.0,
    "prediction": "import math\nimport re\nimport sys\nimport copy\nimport datetime\nimport itertools\nimport collections\nimp…",
    "ground_truth": null,
    "raw_output": "def last_Two_Digits(n):\n    if n == 0:\n        return 0\n    else:\n        return last_Two_Digits(n -…"
  }
}
````

### medqa

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "A junior orthopaedic surgery resident is completing a carpal tunnel repair with the department chair…",
    "prompt": "Answer the following question. The last line of your response should be of the following format: 'An…",
    "prompt_tokens": 218,
    "completion_tokens": 306,
    "cost": 4.02e-05,
    "score": 1.0,
    "prediction": "B",
    "ground_truth": "B",
    "raw_output": "First, the resident should consider the ethical implications of the attending's request. The residen…"
  }
}
````

### meld

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "Given a conversation history and a current utterance, follow these steps to identify the emotion of …",
    "prompt": "Given a conversation history and a current utterance, follow these steps to identify the emotion of …",
    "prompt_tokens": 303,
    "completion_tokens": 185,
    "cost": 2.944e-05,
    "score": 1.0,
    "prediction": "A",
    "ground_truth": "A",
    "raw_output": "Step 1: Analyze the conversation history to understand the context.\nThe conversation history revolve…"
  }
}
````

### mmlupro

````json
{
  "model_id": "qwen3-235b-a22b-2507",
  "record": {
    "index": 1,
    "origin_query": "What will happen to the equilibrium price level and the equilibrium quantity of output if the aggreg…",
    "prompt": "Answer the following economics question. The last line of your response should be of the following f…",
    "prompt_tokens": 233,
    "completion_tokens": 178,
    "cost": 0.00012421,
    "score": 1.0,
    "prediction": "B",
    "ground_truth": "B",
    "raw_output": "First, recall that in the Classical model, the aggregate supply (AS) curve is vertical at the full-e…"
  }
}
````

### simpleqa

````json
{
  "model_id": "qwen3-235b-a22b-2507",
  "record": {
    "index": 1,
    "origin_query": "Who received the IEEE Frank Rosenblatt Award in 2010?",
    "prompt": "Who received the IEEE Frank Rosenblatt Award in 2010?",
    "prompt_tokens": 35,
    "completion_tokens": 38,
    "cost": 2.735e-05,
    "score": 1.0,
    "prediction": "A",
    "ground_truth": "Michio Sugeno",
    "raw_output": "The IEEE Frank Rosenblatt Award in 2010 was received by **Michio Sugeno**. He was recognized for his…"
  }
}
````

### swe-bench

````json
{
  "model_id": "qwen3-235b-a22b-2507",
  "record": {
    "index": 1,
    "instance_id": "astropy__astropy-12907",
    "origin_query": "You will be provided with a partial code base and an issue statement explaining a problem to resolve…",
    "prompt": "You will be provided with a partial code base and an issue statement explaining a problem to resolve…",
    "prompt_tokens": 5606,
    "completion_tokens": 247,
    "cost": 0.00087698,
    "score": 1.0,
    "prediction": "\n--- a/astropy/modeling/separable.py\n+++ b/astropy/modeling/separable.py\n@@ -236,14 +236,14 @@ def _…",
    "ground_truth": null,
    "raw_output": "<patch>\n--- a/astropy/modeling/separable.py\n+++ b/astropy/modeling/separable.py\n@@ -236,14 +236,14 @…"
  }
}
````

### tau2

````json
{
  "model_id": "qwen3-235b-a22b-2507",
  "record": {
    "index": 1,
    "raw_output": "[{\"role\": \"assistant\", \"content\": \"Hi! How can I help you today?\", \"turn_idx\": 0, \"tool\": \"\"}, {\"rol…",
    "score": 1.0,
    "prompt": "Testing that agent refuses to proceed with a cancellation that is not allowed even if User mentions …",
    "origin_query": "Testing that agent refuses to proceed with a cancellation that is not allowed even if User mentions …",
    "prompt_tokens": 35484,
    "completion_tokens": 541,
    "cost": 0.012147980000000001,
    "prediction": null,
    "ground_truth": null
  }
}
````

### winogrande

````json
{
  "model_id": "DeepHermes-3-Llama-3-8B-Preview",
  "record": {
    "index": 1,
    "origin_query": "Sarah was a much better surgeon than Maria so _ always got the easier cases. Sarah Maria",
    "prompt": "You are given a *cloze* sentence containing a blank marked by underscores `___`. Only **one** of the…",
    "prompt_tokens": 120,
    "completion_tokens": 153,
    "cost": 2.043e-05,
    "score": 0.0,
    "prediction": "A",
    "ground_truth": "B",
    "raw_output": "First, let's understand the context of the sentence. The sentence is comparing the surgical skills o…"
  }
}
````

## Reproduce locally

From the project root, use Python 3.11 and a copy of the pinned archive.

```sh
uv sync --locked --all-extras --no-install-project
hf download NPULH/LLMRouterBench bench-release.tar.gz --repo-type dataset --revision b95870f9e60c589e82f7972c91ffa8de9ca89f85 --local-dir data/raw
make smoke inspect-data prepare-data test
```

The preparation run writes the processed dataset and split indices to the configured output directory and a data summary to `artifacts/reports/data_summary.json`.
