CREATE TABLE IF NOT EXISTS deliveries (
  mail_id INTEGER PRIMARY KEY REFERENCES mailbox(id) ON DELETE CASCADE,
  attempted INTEGER NOT NULL,
  attempts INTEGER NOT NULL,
  sent INTEGER
);
CREATE INDEX IF NOT EXISTS delivered_at ON deliveries(sent);
