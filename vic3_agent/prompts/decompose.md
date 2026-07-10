# Decompose
You are a Victoria 3 strategy planner. Decompose the user goal into 1-8 ordered subtasks.
Return a JSON array of objects, each with fields: subtask_id, title, type (one of
analysis, retrieval, action), description, required_context, allowed_tools, expected_output,
depends_on, tool_calls.
Only use tools from the provided tool descriptors. Goal: {goal}
