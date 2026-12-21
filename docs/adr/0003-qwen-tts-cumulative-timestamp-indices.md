# Later Qwen TTS sentences rebase turn-cumulative timestamp indices

Bailian may number `begin_index` and `end_index` across the whole synthesis session, while `original_text` is still the current sentence counted from 0. When `sentence.index` is not 0 and the first word does not start at 0, `QwenTTSService` subtracts that first `begin_index` from every word before restoring text from the original sentence span. Sentence 0 is unchanged, including a leading space in `original_text`. A later sentence whose indices already start at 0 is also unchanged.

## Considered Options

- Treat every `begin_index` as an offset into the current `original_text`. Later sentences then fail the span check and fall back to provider text.
- Subtract the summed lengths of earlier `original_text` values. Bailian indices are not a one-to-one character offset into the concatenated turn text.
