def deduplicate_jobs(jobs: list) -> list:
    """Remove duplicate job postings."""

    unique_jobs = []
    seen_ids = set()
    seen_signatures = set()

    for job in jobs:

        if hasattr(job, "model_dump"):
            job = job.model_dump()

        job_id = str(job.get("job_id", "")).strip()

        title = str(job.get("title", "")).strip().lower()
        company = str(job.get("company", "")).strip().lower()
        location = str(job.get("location", "")).strip().lower()

        # The same advert is often reposted under a new ID, so check both
        # the source ID and the title, company and location.
        signature = (title, company, location)
        known_company = company not in ("", "unknown", "none")

        if job_id and job_id in seen_ids:
            continue

        if known_company and signature in seen_signatures:
            continue

        if job_id:
            seen_ids.add(job_id)

        seen_signatures.add(signature)

        unique_jobs.append(job)

    return unique_jobs