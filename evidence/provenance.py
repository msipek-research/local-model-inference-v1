
def has_exact_evidence(evidence: object, description: str) -> bool:
    """Check for a nonblank, verbatim excerpt in the original description."""
    return isinstance(evidence, str) and bool(evidence.strip()) and evidence in description


def has_source_evidence(evidence: object, description: str) -> bool:
    """Accept a verbatim excerpt with case differences."""
    return isinstance(evidence, str) and has_exact_evidence(evidence.casefold(), description.casefold())


