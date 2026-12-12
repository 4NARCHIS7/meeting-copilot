-- Connected folders (ADR 0007): how many times in a row reading a file's current content
-- failed for a reason that may pass (the worker timed out under load, or crashed). Such a
-- file is read again on the next passes, up to a limit, instead of waiting for an edit;
-- a file that cannot be read (damaged, encrypted) gets the limit at once.
ALTER TABLE folder_files ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0);
