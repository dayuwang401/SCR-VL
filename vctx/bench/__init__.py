"""Benchmark harness with two decoupled tracks (see AGENTS.md):
  infra track: edit policy frozen ("v0"), vary KV-cache rebuild algorithms; measures accuracy AND latency.
  edit  track: infra frozen (exact prefix rebuild), vary edit policies; measures final accuracy only.
"""
