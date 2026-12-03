# Schema

This project uses the shared PostgreSQL schema managed by `business_services_db`,
matching `archives_scraper`. See the
[canonical database reference](../../business_services_db/reference/ARCHIVES_DB_AND_FILE_SERVER_REFERENCE.md).

## Key Tables Used

- `files`
- `file_locations`
- `file_contents` (Note: unused `mpnet` fields have been removed)
- `file_content_fts_chunks`
- `file_content_failures`
- `file_date_mentions`
- `contracts` (Included for parity with production DB schema)

## File-Location Indexes

The `FileLocation` model includes both file-location indexes:

- `ix_file_locations_file_id`: non-unique B-tree index on `file_id`
  (Alembic revision `21d6b8f0a4c9`).
- `uq_file_locations_path_ci`: unique B-tree index on
  `lower(file_server_directories), lower(filename)`
  (Alembic revision `6f29a1c8d3e0`).

Path uniqueness is independent of `file_id` and uses PostgreSQL `lower()` under
the database collation, not Python case folding. Original path spelling and
nullable columns are preserved; a NULL in either path component retains
PostgreSQL's ordinary NULL-distinct unique-index behavior.
The worker only reads file locations. These model declarations mirror the
migrated schema; they do not execute migrations or change location writers.

## Contract Notes

- `file_contents.file_hash` is the primary key and is upserted for idempotency.
- `file_content_failures.file_hash` is a single active failure row per file hash.
- On successful content upsert, corresponding failure row is deleted.
- Successful content upsert also replaces existing `file_content_fts_chunks` rows with batched 20,000-character chunks derived from the extracted text.
- `file_date_mentions` is keyed by `(file_hash, mention_date, granularity)`.
- When date extraction is enabled, successful file processing replaces all existing `file_date_mentions` rows for that file hash with the newly extracted set.

## Non-Negotiable

- No repo-managed migrations
- No migration files in v1
