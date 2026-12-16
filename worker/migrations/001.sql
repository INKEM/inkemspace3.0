CREATE TABLE IF NOT EXISTS threads (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  path TEXT NOT NULL,
  closed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS comments (
  id INTEGER PRIMARY KEY,
  thread TEXT NOT NULL REFERENCES threads(id),
  parent INTEGER REFERENCES comments(id),
  name TEXT NOT NULL,
  email TEXT NOT NULL,
  website TEXT NOT NULL DEFAULT '',
  body TEXT NOT NULL,
  author INTEGER NOT NULL DEFAULT 0,
  state TEXT NOT NULL CHECK(state IN ('pending','approved','hidden','spam','trash')),
  pinned INTEGER NOT NULL DEFAULT 0,
  created INTEGER NOT NULL,
  browser TEXT,
  unsubscribe TEXT UNIQUE,
  notified INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS discussion ON comments(thread,state,parent,created);
CREATE INDEX IF NOT EXISTS trusted ON comments(browser,email,name,state);
CREATE TABLE IF NOT EXISTS limits_log (client TEXT NOT NULL, created INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS recent ON limits_log(created);
CREATE TABLE IF NOT EXISTS mailbox (
  id INTEGER PRIMARY KEY,
  recipient TEXT NOT NULL,
  subject TEXT NOT NULL,
  body TEXT NOT NULL,
  link TEXT NOT NULL,
  unsubscribe TEXT,
  created INTEGER NOT NULL
);
