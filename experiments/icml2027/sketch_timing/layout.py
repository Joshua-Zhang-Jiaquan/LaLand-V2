"""Fixed policy, clock, domain and chronological phase order."""

_MODES = ("L", "S", "F", "R")
_CLOCKS = ("cpu", "thread", "wall")
_DOMAINS = ("English", "Chinese", "math", "QA")
_PHASES = ("init", "trace_setup", "prompt_projection", "prefill", "native_row",
           "query_projection", "first_retrieval", "first_features", "first_prediction",
           "feedback", "second_retrieval", "second_features", "second_prediction",
           "observe", "commit", "trace_commit", "record", "release")
