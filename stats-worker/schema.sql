CREATE TABLE IF NOT EXISTS totals (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  visitors INTEGER NOT NULL DEFAULT 0,
  views INTEGER NOT NULL DEFAULT 0
);
INSERT OR IGNORE INTO totals (id) VALUES (1);

-- No raw visitor IDs, IPs, timestamps or visitor-to-page history.
CREATE TABLE IF NOT EXISTS visitors (digest TEXT PRIMARY KEY) WITHOUT ROWID;
CREATE TRIGGER IF NOT EXISTS count_first_visit AFTER INSERT ON visitors BEGIN
  UPDATE totals SET visitors = visitors + 1 WHERE id = 1;
END;
CREATE TABLE IF NOT EXISTS pages (
  path TEXT PRIMARY KEY,
  views INTEGER NOT NULL
) WITHOUT ROWID;
