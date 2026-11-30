"""Misconception rules, one module per operation; importing a module registers its rules."""

# Imported for the side effect of registering their rules; one module per operation.
from learning_agent.domain.rules import add_sub as add_sub
from learning_agent.domain.rules import mul_div as mul_div
from learning_agent.domain.rules._registry import RULES, Rule

__all__ = ["RULES", "Rule"]
