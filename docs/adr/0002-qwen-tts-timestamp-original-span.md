# Qwen TTS timestamps follow the original sentence span

`QwenTTSService` rebuilds each Bailian word timestamp from the sentence's `original_text` and the word's `begin_index`/`end_index`. The provider `text` supplies timing only. Characters between one span and the next stay on the previous token when there is one. Separators after the last span stay on the last token. A later word list for the same sentence continues from the offset already restored. When those indices are missing or do not name a forward span of the sentence, the service falls back to aligning the provider text against the spoken sentence.

A sentence that contains characters written without spaces keeps `includes_inter_frame_spaces` on, including when a timestamp token holds more than one of those characters.
