<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.svg">
  <img src="assets/header-light.svg" width="100%" alt="Nagizaaz Shaik, generative and agentic AI engineer"/>
</picture>

<div align="center">

[![Portfolio](https://img.shields.io/badge/Portfolio-141414?style=flat-square&logo=vercel&logoColor=white)](https://nagizaaz.vercel.app)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/nagizaazshaik)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-FFD21E?style=flat-square&logoColor=black)](https://huggingface.co/9mark9)
[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/shaikizaaz)
[![Security Researcher](https://img.shields.io/badge/Security%20Researcher-GHSA%20advisories-c3182b?style=flat-square&logo=github&logoColor=white)](https://nagizaaz.vercel.app)

</div>

**I build LLM gateways, agent memory and red-team tools, and I report what they measure, including when my own model loses.**
I am a generative AI and LLM engineer focused on fintech, working toward a DBA in Applied AI at Belhaven University. My research is about how AI fails: agent security and robustness.

**Start here:** [guard-gap-detector](https://github.com/shaikn6/guard-gap-detector) (agent security), [llm-gateway](https://github.com/shaikn6/llm-gateway) (LLM infrastructure) and [fin-lora](https://github.com/shaikn6/fin-lora) (robustness research) — the three to read first.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/shaikn6/shaikn6/output/evidence-dark.svg">
  <img src="https://raw.githubusercontent.com/shaikn6/shaikn6/output/evidence-light.svg" width="100%" alt="Merged upstream pull requests, published security advisories, live demos and tests"/>
</picture>

### Merged into other people's projects

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/shaikn6/shaikn6/output/ticker-dark.svg">
  <img src="https://raw.githubusercontent.com/shaikn6/shaikn6/output/ticker-light.svg" width="100%" alt="Scrolling list of merged pull requests in crewAI, Ray, DSPy, MLflow and other projects"/>
</picture>

The ticker rebuilds every day from the GitHub API. The code fixes include [a streaming event bug in crewAI](https://github.com/crewAIInc/crewAI/pull/8061) that I had reported, a path-containment fix in GENesis-AGI, a restart bug in mercury-agent and a manifest error in backtest-integrity-guard. Most of the rest fix documentation that no longer matched the code.

### Found it, reported it, got credit

Five GitHub security advisories list me as the reporter, and each one is published:

| Project | Finding | Severity |
|---|---|---|
| [femto/minion](https://github.com/femto/minion/security/advisories/GHSA-m5v3-6ccr-cfgx) | A sandbox bypass: Python's `str.format()` reached private attributes inside an AI-agent code executor. Fixed in 0.1.22 | Low |
| [yaroslaff/evalidate](https://github.com/yaroslaff/evalidate/security/advisories/GHSA-qjv2-hm6m-46vp) | The same bug class in a standalone safe-eval library. Fixed in 2.1.5 | Low |
| [Zipstack/unstract](https://github.com/Zipstack/unstract/security/advisories/GHSA-ccvf-g5c7-hvqh) | An unauthenticated runner API could start any container through the mounted Docker socket. Fixed in 0.203.0 | Critical |
| [theopenco/llmgateway](https://github.com/theopenco/llmgateway/security/advisories/GHSA-f7xp-798c-mghg) | The session signing secret fell back to a committed default. This is a different project from my own llm-gateway | High |
| [chunxiaoxx/nautilus-compass](https://github.com/chunxiaoxx/nautilus-compass/security/advisories/GHSA-5f3j-px8j-54xj) | Unauthenticated cross-project memory disclosure and a path escape in the v14 HTTP API | High |

I turned the first finding into a tool, [guard-gap-detector](https://github.com/shaikn6/guard-gap-detector). It is a read-only static detector, and it separates all 3 vulnerable fixtures from all 5 clean ones on its synthetic corpus. Those are eight fixtures I wrote, so it is not an accuracy estimate.

### Honest results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/shaikn6/shaikn6/output/results-dark.svg">
  <img src="https://raw.githubusercontent.com/shaikn6/shaikn6/output/results-light.svg" width="100%" alt="Seven comparisons of my models against plain baselines, with the repository's own caveat for each"/>
</picture>

A plain baseline beat my model in most of these. Every number is from the linked repository, and the caveat under each one is quoted from that repository's own README.

### Systems I built

| | |
|---|---|
| **[llm-gateway](https://github.com/shaikn6/llm-gateway)** · `Python` `FastAPI` `Redis` | One OpenAI-compatible endpoint in front of Anthropic, OpenAI and Ollama, with caching, rate limits, A/B routing and cost tracking. 501 tests at 100% line coverage, and CI fails under 95%. |
| **[lethe](https://github.com/shaikn6/lethe)** · `Go` · [demo](https://huggingface.co/spaces/9mark9/lethe-agent-memory) | An agent memory server whose ranking learns from which memories helped. On held-out LoCoMo conversations it puts 0.707 of the evidence in the top 10, against 0.641 for the best hand-set weights. On LongMemEval it only ties the best hand-set rule. |
| **[fin-lora](https://github.com/shaikn6/fin-lora)** · `PyTorch` `PEFT` · [demo](https://huggingface.co/spaces/9mark9/fin-lora-attack-demo) | LoRA-tuned financial sentiment models, and the attack that breaks them. Five inert appended words move a gated cascade's error from 13% to 58%. An adversarially trained adapter keeps the right label on 99.5% of nine planted-label phrasings it never trained on (against 58.2% untrained), though a broader five-market test still forces it to Bullish on 34-55% of items. |
| **[llm-safety-auditor](https://github.com/shaikn6/llm-safety-auditor)** · [demo](https://huggingface.co/spaces/9mark9/llm-safety-auditor) | Scores a model against the OWASP LLM Top 10. It has 50 curated attack prompts, a mutation engine, a 6-layer detector and PDF reports. 645 tests at 98.55% coverage. |
| **[finance-agent-crew](https://github.com/shaikn6/finance-agent-crew)** | Turns a stock ticker into a sourced research brief from SEC, market and news data, and runs offline with no API keys. 340 tests at 99.89% coverage. Its BUY, HOLD or SELL call has never been scored against later returns, and the README says so. |
| **[readme-truth](https://github.com/shaikn6/readme-truth)** · `GitHub Action` | Checks a README's claims against the code. A hand audit of 22 repositories found 76 discrepancies across 18 of them. |

<details>
<summary><b>How a request moves through llm-gateway</b></summary>
<br/>

```mermaid
flowchart LR
    C([Client]) --> RL{Rate limit}
    RL -- over limit --> E429([429])
    RL -- Redis down --> E503([503, fails closed])
    RL --> CA{Exact-match cache}
    CA -- hit --> C
    CA -- miss --> R[Router by model prefix]
    R --> A[Anthropic]
    R --> O[OpenAI]
    R --> L[Ollama, local]
    A --> U[Usage and cost tracker]
    O --> U
    L --> U
    U --> C
```

The diagram follows the architecture section of the [llm-gateway README](https://github.com/shaikn6/llm-gateway#readme). The rate limiter fails closed when Redis is down, and the cache degrades to a miss.

</details>

### Lab work and research code

- **Melt-pond segmentation.** [damie-unet](https://github.com/shaikn6/damie-unet) is a small U-Net trained on the DAMIE sea-ice data. It scores a pond IoU of 0.9555 ± 0.0053 over three seeds on the 20-image test split. The README is clear that this is not a reproduction of the paper, and that differences of about 0.01 are noise.
- **Open pull requests to research code**, each with no reviews yet: [concordia](https://github.com/google-deepmind/concordia/pull/472) (Google DeepMind), [CODA](https://github.com/justinkay/coda/pulls?q=author%3Ashaikn6) (two), [Molmo2Fish](https://github.com/tidalove/molmo2fish/pull/3), [INQUIRE](https://github.com/inquire-benchmark/INQUIRE/pull/8), [HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG/pull/199), [kastle-drawbridge](https://github.com/kastle-lab/kastle-drawbridge/pull/66), [LLMRouter](https://github.com/ulab-uiuc/LLMRouter/pulls?q=author%3Ashaikn6) (two) and [MTEB](https://github.com/embeddings-benchmark/mteb/pulls?q=author%3Ashaikn6+is%3Apr) (four finance tasks, with the matching datasets already on [Hugging Face](https://huggingface.co/9mark9)).

<details>
<summary><b>Research in progress</b></summary>
<br/>

Each paper asks one question. None is posted yet.

1. *When Vendoring Defeats the Patch: A Cross-Repository Measurement of a Sandbox-Guard Bypass in AI-Agent Code Interpreters.* Does copied code keep a sandbox bypass alive after the upstream fix?
2. *Fragile in Different Ways: How Planted Text Moves Small Financial Sentiment Models Across Five Markets.* Does it depend on phrasing and model size?
3. *When Is a Complex Credit Model Worth It?* Accuracy, expected cost, calibration and approval parity on four lending portfolios. Code: [credit-arena](https://github.com/shaikn6/credit-arena).
4. *The Weakest Link: Word-Level Attacks on a Confidence-Gated Cascade for Financial Sentiment.* Can a few words silence the cheap gate that decides what reaches the large model?
5. *How Much Does Reinforcement Learning Add to Optimal Execution?* PPO against exact optima and tuned signal rules. Code: [exec-rl](https://github.com/shaikn6/exec-rl).
6. *What Does a Correct Answer Cost?* Energy per correct financial-sentiment label on a laptop.
7. *Do Machine-Learning Collision-Risk Models Catch the Conjunctions That Matter?* A replication and extension of the ESA collision avoidance challenge.
8. *How Wrong Is Predicted Seabed Depth Where No Ship Has Been?* Whole-basin transfer errors for gravity-based bathymetry.
9. *How Far Can You Blur a Location?* Privacy masking and the stability of a satellite-based flood-risk score.
10. *Where Can a Gift-Card Scam Be Stopped?* A stage-by-stage evidence map and an early-detection test on real robocalls.
11. *Who Wrote This, and Who Gets Blamed?* Divergence limits, rewording and false accusations when tracing text to the model that produced it.

</details>

### Try it

Eight live demos on Hugging Face: [llm-safety-auditor](https://huggingface.co/spaces/9mark9/llm-safety-auditor) · [fin-lora-attack-demo](https://huggingface.co/spaces/9mark9/fin-lora-attack-demo) · [lethe-agent-memory](https://huggingface.co/spaces/9mark9/lethe-agent-memory) · [rag-compliance-intelligence-demo](https://huggingface.co/spaces/9mark9/rag-compliance-intelligence-demo) · [agent-autopsy-demo](https://huggingface.co/spaces/9mark9/agent-autopsy-demo) · [ml-fairness-audit-demo](https://huggingface.co/spaces/9mark9/ml-fairness-audit-demo) · [nano-finbert-demo](https://huggingface.co/spaces/9mark9/nano-finbert-demo) · [timesfm-forecaster](https://huggingface.co/spaces/9mark9/timesfm-forecaster)

### Stack

`Python` `Go` `SQL` `TypeScript` · `PyTorch` `PEFT` `FastAPI` `Redis` `LangGraph` `MCP` · `AWS` `Terraform` `Docker` `GitHub Actions`

**Certifications:** AWS Machine Learning – Specialty · AWS Data Engineer – Associate · GCP Professional Data Engineer · Snowflake SnowPro Advanced: Data Engineer · dbt Analytics Engineering

<details>
<summary><b>Activity</b></summary>
<br/>
<div align="center">

<img src="https://raw.githubusercontent.com/shaikn6/shaikn6/output/activity-graph.svg" alt="Contribution activity over the last year" width="100%"/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/shaikn6/shaikn6/output/github-snake-dark.svg">
  <img src="https://raw.githubusercontent.com/shaikn6/shaikn6/output/github-snake.svg" alt="Contribution snake" width="100%"/>
</picture>

</div>
</details>

<div align="center">

<sub><!--REPO_COUNT_START-->33 public repos<!--REPO_COUNT_END--> · <a href="https://nagizaaz.vercel.app">Portfolio</a> · <a href="https://huggingface.co/9mark9">Hugging Face</a> · <a href="https://www.kaggle.com/shaikizaaz">Kaggle</a> · <a href="https://www.linkedin.com/in/nagizaazshaik">LinkedIn</a></sub>

</div>
