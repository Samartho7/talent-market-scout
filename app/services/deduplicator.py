def deduplicate_postings(postings: list[dict]) -> tuple[list[dict], int]:
    """
    Removes duplicate job postings by Adzuna ID and (title, company, location) signature.
    Returns (unique_postings, duplicates_removed_count).
    """
    seen_ids: set[str] = set()
    seen_signatures: set[tuple[str, str, str]] = set()
    unique_postings: list[dict] = []

    for post in postings:
        post_id = str(post.get("id", "")).strip()
        signature = (
            post.get("title", "").lower().strip(),
            post.get("company", "").lower().strip(),
            post.get("location", "").lower().strip(),
        )

        if post_id and post_id in seen_ids:
            continue
        if signature in seen_signatures:
            continue

        if post_id:
            seen_ids.add(post_id)
        seen_signatures.add(signature)
        unique_postings.append(post)

    duplicates_removed = len(postings) - len(unique_postings)
    return unique_postings, duplicates_removed