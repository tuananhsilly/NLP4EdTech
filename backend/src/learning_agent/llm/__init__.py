"""LLM adapter (07 §5.1 `llm`, §12): OpenAI-compatible client with record/replay and call log.

Only `chat`, `spec.generator`, `kb` tagging and `eval` judges may import this package; the
deterministic core may not (tests/test_architecture.py).
"""
