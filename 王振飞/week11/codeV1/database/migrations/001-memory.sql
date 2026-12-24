CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS conversations (
  id uuid PRIMARY KEY, owner_id uuid NOT NULL, title text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS conversations_owner ON conversations(owner_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS agent_runs (
  id uuid PRIMARY KEY, conversation_id uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  client_message_id uuid NOT NULL, status text NOT NULL DEFAULT 'running',
  stats jsonb NOT NULL DEFAULT '{}', guard text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now(), finished_at timestamptz,
  UNIQUE(conversation_id, client_message_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_run ON agent_runs(conversation_id) WHERE status = 'running';
ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS runner_pid integer;
ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS runner_host text;
CREATE TABLE IF NOT EXISTS messages (
  id uuid PRIMARY KEY, sequence bigserial UNIQUE, conversation_id uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  run_id uuid REFERENCES agent_runs(id) ON DELETE CASCADE,
  role text NOT NULL CHECK(role IN ('user','assistant')), content text NOT NULL,
  status text NOT NULL, sources jsonb NOT NULL DEFAULT '[]', created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE(run_id, role)
);
CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id, sequence);
CREATE TABLE IF NOT EXISTS agent_trace_events (
  id uuid PRIMARY KEY, run_id uuid NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
  sequence bigserial UNIQUE, payload jsonb NOT NULL, updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS trace_run ON agent_trace_events(run_id, sequence);
CREATE TABLE IF NOT EXISTS conversation_summaries (
  conversation_id uuid PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
  content text NOT NULL, covered_sequence bigint NOT NULL, updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS memories (
  id uuid PRIMARY KEY, owner_id uuid NOT NULL, content text NOT NULL CHECK(length(content) BETWEEN 1 AND 2000),
  category text NOT NULL CHECK(category IN ('preference','fact','decision','explicit')),
  slot text NOT NULL, version integer NOT NULL DEFAULT 1, embedding vector(1024),
  embedding_model text, index_error text, created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE(owner_id, slot)
);
CREATE INDEX IF NOT EXISTS memories_owner ON memories(owner_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS memory_sources (
  memory_id uuid NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  message_id uuid NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  PRIMARY KEY(memory_id, message_id)
);
CREATE TABLE IF NOT EXISTS memory_index_jobs (
  memory_id uuid PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
  version integer NOT NULL, attempts integer NOT NULL DEFAULT 0, next_attempt_at timestamptz NOT NULL DEFAULT now(),
  last_error text, updated_at timestamptz NOT NULL DEFAULT now()
);
