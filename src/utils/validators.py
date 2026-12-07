"""Input validation shared by CLI and UI entry points."""


def validate_channel_identifier(value: str) -> str:
    """Return a normalized public handle or channel ID, or raise ValueError."""
    identifier = value.strip()
    if not identifier:
        raise ValueError("Enter a YouTube channel handle or channel ID.")
    if any(char.isspace() for char in identifier):
        raise ValueError("Channel handles and IDs cannot contain spaces.")
    return identifier


def validate_video_limit(value: int, maximum: int = 50) -> int:
    if not 0 <= value <= maximum:
        raise ValueError(f"Video limit must be between 0 and {maximum}.")
    return value
