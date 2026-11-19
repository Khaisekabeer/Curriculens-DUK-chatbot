# 04 · Generation & prompting — turning sources into a good answer

Code: [duk_tutor/tutor.py](../duk_tutor/tutor.py), [duk_tutor/llm.py](../duk_tutor/llm.py)

## 1. How an LLM generates text

A decoder-only LLM is a function: *tokens so far → probability of every possible next token*.

```
"The capital of France is"  ──► Llama ──► {" Paris": 0.92, " a": 0.02, ...}
```

Generation is a loop: pick a token, append it, repeat (**autoregressive** decoding).

- **Temperature** rescales the probabilities before sampling. `0` = always the
  most likely token (deterministic; used for the judge and query rewriting).
  `0.3` = mostly focused with a little variety (our tutor). `>1` = creative/chaotic.
- **top_p = 0.9** (nucleus sampling): sample only from the smallest set of tokens whose
  probabilities add up to 90%. This cuts off the long tail of nonsense.
- **Context window (`num_ctx`)**: how many tokens the model can "see" at once
  (prompt + answer). We use **4,096**. We first tried 8,192, and the 3B model then failed to
  load on the 4 GB GPU, because the *KV cache* (stored attention keys/values for every token)
  grows linearly with the window. Budget: rules ~350 + 6 sources ~2,500 + history (each
  message trimmed to 800 chars) + answer. If a prompt overflows, Ollama silently cuts the
  **beginning**, which is the system prompt with our rules, so we trim history instead.

## 2. Ollama

[Ollama](https://ollama.com) is a local LLM server. It:
- stores models in the **GGUF** format, **quantized** to 4 bits (`Q4_K_M`): the
  3B model is 2.0 GB instead of 6.4 GB in fp16, with little quality loss;
- runs them with `llama.cpp` on GPU (your GTX 1650) and/or CPU;
- exposes an HTTP API on port `11434`.

Because it's a separate server, our Python code only needs `DUK_OLLAMA_HOST` to
reach it anywhere (host, Docker container, another machine).

## 3. Chat templates and roles

The model was trained on conversations formatted with special tokens. For Llama 3:

```
<|start_header_id|>system<|end_header_id|>  You are the DUK AI Tutor ... <|eot_id|>
<|start_header_id|>user<|end_header_id|>    SOURCES ... STUDENT: ... <|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
```

We send a list of `{"role": "system"|"user"|"assistant", "content": ...}` and
Ollama applies the template. The **system** message sets persistent behaviour; the
**user** message carries the sources and the question.

## 4. The prompt: persona + grounding rules

`SYSTEM_PROMPT` in [tutor.py](../duk_tutor/tutor.py) combines two goals that can conflict:

1. **Syllabus expert**: facts must come from the sources and be cited `[S1]`.
2. **Tutor**: teaching *may* use the model's general knowledge.

v1 told the model "Do NOT say I cannot answer… you are a highly capable AI", and
the user message said "Answer based on the above context". Those contradict each
other, and the model resolved the conflict by **inventing** ("Web Engineering is
actually titled Natural Language Processing…"). v2 states clearly *which kind* of
statement needs a source:

> Facts about the DUK syllabus (codes, credits, outcomes, modules, references…)
> MUST come from the SOURCES. Cite them. If the sources do not contain it, say so.
> When you teach a concept you may use general knowledge.

**Citations** (`[S1]`, `[S2]`) do three things: the student can verify the answer, the
model is nudged to stay grounded (it must point at something), and we can
*measure* grounding automatically (citation rate in the eval).

How the sources are formatted (`format_sources()`):
```
[S1] School: School of Digital Sciences
Programmes: ...
Syllabus year(s): 2025, 2026
Course: Web Engineering (M4220252)

Course Code Title of the course ... Module Content 1 Design, HTML5 Elements ...
```

## 5. Conversation memory

LLMs are **stateless**: every request must include the earlier conversation. We
send the last `max_history_turns = 6` messages. We store only the raw
question/answer in history, *not* the old sources, to keep the prompt small. Fresh
sources are retrieved every turn.

## 6. Query condensation (fixing follow-ups)

From the v1 logs:
```
User: can i get the syllabus of web engineering   → good answer
User: id it for which course                      → "Please provide the course details"
```
The follow-up was sent to the *retriever* as-is, and "id it for which course"
matches nothing. v2 first asks the LLM (temperature 0, JSON mode) to rewrite it:

```
"is it for which course"  ──► "Which programme is the Web Engineering (M4220252) course part of?"
```

Then we search with the rewritten query and answer the *original* message. The UI
shows "searched for: …" so you can see it working. This costs one extra short
LLM call (~1 s), and only when there is history.

**JSON mode** (`format="json"` in Ollama) forces syntactically valid JSON output, so
`json.loads` doesn't fail on chatty text like "Sure! Here is the query: …".

## 7. Streaming

Without streaming the student stares at a spinner for 10–20 s. With streaming the
first words appear after ~1–2 s (**time-to-first-token, TTFT**), and perceived speed
improves a lot even though the total time is unchanged.

`LLM.stream()` is a **generator** (`yield`): it hands back each piece as soon as
Ollama sends it. `Tutor.stream()` is also a generator and yields typed events:

```python
{"type": "sources", ...}   # first, so the UI can show sources immediately
{"type": "token", "text": "..."}   # many
{"type": "done", "timings": {...}}
```

The CLI renders them with `rich.Live`; the API turns them into Server-Sent Events (chapter 07).

## 8. Latency budget (typical, this laptop)

| Stage | Time |
|---|---|
| Condense (only with history) | ~1–2 s |
| Dense + BM25 + RRF | ~50–150 ms |
| Cross-encoder (12 pairs, CPU) | ~0.8–1 s |
| First token (3B on GTX 1650) | ~1–3 s |
| Full answer (~400 tokens) | ~10–25 s |

Every turn's timings are logged to `data/chat_logs/YYYY-MM-DD.jsonl`.

## Exercises
1. Remove the "Cite them" line from the prompt and compare the citation rate in the eval.
2. Ask "what is the fee structure?" Does the tutor refuse properly?
3. Try `DUK_LLM_MODEL=llama3.2:1b`: faster, but how does quality change?
