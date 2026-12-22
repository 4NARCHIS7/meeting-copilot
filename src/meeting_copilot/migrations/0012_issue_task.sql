-- The task a draft was made from. A new summary words the same task differently, and its
-- task_key with it: the utterance, the quote and the owner tell that the task has a draft
-- already. NULL in drafts made before this migration: those are found by task_key and title.
ALTER TABLE action_item_issues ADD COLUMN t_start REAL;
ALTER TABLE action_item_issues ADD COLUMN quote TEXT;
ALTER TABLE action_item_issues ADD COLUMN owner TEXT;
-- 1 once the user changed the draft: a new summary must not touch it any more.
ALTER TABLE action_item_issues ADD COLUMN edited INTEGER NOT NULL DEFAULT 0;
UPDATE action_item_issues SET edited = 1 WHERE status = 'draft' AND updated_at <> created_at;
