"""Prints a line when imported, which a forkserver that preloads it must write once, not once per fork."""

PRINTED = "printed by forked_agent_function_print_at_import"

print(PRINTED)
