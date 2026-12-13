"""What plan mode (plan.py) and direct mode (direct.py) templates share."""


class TemplateError(Exception):
    """The template is inconsistent, or cannot be filled in or turned into SQL for this question."""
