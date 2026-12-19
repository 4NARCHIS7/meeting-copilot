-- Connected folders: why a file or a folder was not (fully) read, as codes with numbers
-- (JSON, see notes.py). The web UI words them in Russian; the English text in `reason` and
-- `error` stays for the command line and the logs. Rows written before this have no codes:
-- the UI then names only their status, until the file is read again.
ALTER TABLE folder_files ADD COLUMN reason_codes TEXT;
ALTER TABLE folders ADD COLUMN error_codes TEXT;
