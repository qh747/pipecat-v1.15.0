# Qwen chat completions use the Bailian workspace host

`QwenLLMService` calls Bailian Chat Completions at `https://{workspace_id}.{region}.maas.aliyuncs.com/compatible-mode/v1`. `region` defaults to `cn-beijing`. `workspace_id` is required. `base_url` replaces that host when set.

A Bailian API key belongs to one region. `https://dashscope.aliyuncs.com/compatible-mode/v1` and `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` are not the default, because a key from another region is rejected there.
