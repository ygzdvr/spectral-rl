## mechanistic probes

synthetic tasks that test specific sequence modeling capabilities.
all use vocab_size=64 with special tokens: 0=pad, 1=bos, 2=sep, 3=query, 4=marker.

### retrieval tasks (favor attention)

- **copy**: `[bos] a1 a2 ... ak [sep] a1 a2 ... ak [pad]` — memorize a prefix and reproduce it after the separator. tests verbatim recall over long distances.

- **induction**: `[bos] ... A B ... A ? [pad]` — see the bigram (A, B) once, then when A appears again, predict B. tests the classic induction head pattern.

- **associative**: `[bos] k1 v1 k2 v2 ... kn vn [sep] kq ?` — memorize key-value pairs, then given a query key, retrieve the corresponding value. tests associative memory.

- **selective_copy**: `[bos] x1 [m] x2 x3 [m] x4 ... [sep] x2 x4 ...` — copy only the tokens preceded by a marker, ignoring unmarked ones. tests selective attention/gating.

- **needle**: `[bos] ... needle_token ... [query] ?` — find and retrieve a single token placed at a random position in a haystack of random tokens. tests long-range retrieval.

### aggregation tasks (favor state space models)

- **counting**: `[bos] x1 x2 ... xn [sep] query_token count` — count how many times a query token appears in the sequence. tests running state accumulation.

- **parity**: `[bos] x1 x2 ... xn [sep] query_token parity` — compute whether a query token appears an even or odd number of times. tests global aggregation with a simple binary output.

- **state_tracking**: `[bos] input1 input2 ... inputN [query] final_state` — simulate a fixed 4-state finite automaton over a sequence of inputs and predict the final state. tests sequential state maintenance.

### architectures

each task is run with multiple mixer configurations:

**single-type (all layers same):** attn, stu, mamba

**mixed-head (parallel mixers per layer, weighted sum):** attn_stu, attn_mamba, stu_mamba, attn_stu_mamba

**alternating-layer (each layer uses one mixer, cycling):** alt_attn_stu, alt_attn_mamba, alt_stu_mamba, alt_attn_stu_mamba

all variants are approximately parameter-matched via tuned d_model values.
