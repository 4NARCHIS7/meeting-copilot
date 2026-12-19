-- Search keeps every chunk vector in memory (kb/search.py, VectorIndex). Until now any
-- write made the next search read all of them again (AUDIT P2). Chunk ids only grow
-- (0006), so new chunks are simply the ids above the highest one loaded; two more counters
-- tell the index what else happened since its snapshot:
--   index_deletes   chunks went away: drop their rows, keep the rest;
--   index_rewrites  a vector or a chunk changed in place: read everything again.
-- index_version still moves on every change, so one read tells whether anything did.
INSERT INTO kb_meta (key, value) VALUES ('index_deletes', '0'), ('index_rewrites', '0');

DROP TRIGGER chunks_after_delete;
CREATE TRIGGER chunks_after_delete AFTER DELETE ON chunks BEGIN
    DELETE FROM chunks_fts WHERE rowid = old.id;
    UPDATE kb_meta SET value = CAST(value AS INTEGER) + 1
     WHERE key IN ('index_version', 'index_deletes');
END;

DROP TRIGGER chunk_vectors_after_update;
CREATE TRIGGER chunk_vectors_after_update AFTER UPDATE ON chunk_vectors BEGIN
    UPDATE kb_meta SET value = CAST(value AS INTEGER) + 1
     WHERE key IN ('index_version', 'index_rewrites');
END;

-- Nothing updates a chunk today; if something ever does, its workspace or vector row in
-- memory may be stale, so it counts as a rewrite.
CREATE TRIGGER chunks_after_update AFTER UPDATE ON chunks BEGIN
    UPDATE kb_meta SET value = CAST(value AS INTEGER) + 1
     WHERE key IN ('index_version', 'index_rewrites');
END;
