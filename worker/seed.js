// Fictional readers, only inserted into a brand new local preview.
export async function seed(db, pages) {
  if ((await db.prepare('SELECT COUNT(*) AS n FROM comments').first()).n || !pages['work:014'])
    return
  const add = (
    id,
    name,
    body,
    hours,
    parent = null,
    state = 'approved',
    thread = 'work:014',
    author = 0,
  ) =>
    db
      .prepare(
        'INSERT INTO comments(id,thread,name,email,body,created,parent,state,author,unsubscribe) VALUES(?,?,?,?,?,?,?,?,?,?)',
      )
      .bind(
        id,
        thread,
        name,
        'reader' + id + '@example.invalid',
        body,
        Date.now() - hours * 3600000,
        parent,
        state,
        author,
        author ? null : crypto.randomUUID(),
      )
  const records = [
    add(
      1,
      '南窗',
      '“血肉如思绪般生长。”\n\n读到最后，又翻回去看了第一句。原来开头就已经在讲结尾了。',
      32,
    ),
    add(
      2,
      '一杯为品',
      '写到结尾时，我也重新读了一遍开头。谢谢你读得这么仔细。',
      26,
      1,
      'approved',
      'work:014',
      1,
    ),
    add(3, '长夏', '有些东西写下来的时候，唯一的读者就是以后的自己。', 12),
    add(4, '江岸', '读完以后，我想起了藏在旧手机备忘录里的一首诗。', 2, null, 'pending'),
    db
      .prepare('INSERT INTO mailbox(recipient,subject,body,link,created) VALUES(?,?,?,?,?)')
      .bind(
        'author@example.invalid',
        '待审核 · 无人欣赏的意义',
        '江岸 写道\n\n读完以后，我想起了藏在旧手机备忘录里的一首诗。',
        '/local/admin/#review-4',
        Date.now() - 7200000,
      ),
  ]
  if (pages['collection:lanshan'])
    records.push(
      add(5, '秋灯', '喜欢《春天（一）》的最后一节。', 48, null, 'approved', 'collection:lanshan'),
    )
  if (pages['page:friends'])
    records.push(
      add(6, '迟雨', '顺着友链找到了好几位还在写日记的朋友。', 4, null, 'pending', 'page:friends'),
      db
        .prepare('INSERT INTO mailbox(recipient,subject,body,link,created) VALUES(?,?,?,?,?)')
        .bind(
          'author@example.invalid',
          '待审核 · 友链',
          '迟雨 写道\n\n顺着友链找到了好几位还在写日记的朋友。',
          '/local/admin/#review-6',
          Date.now() - 14400000,
        ),
    )
  if (pages['gallery:aitarot'])
    records.push(
      add(7, '舟子', '喜欢这一组里重复出现的几何线条。', 39, null, 'approved', 'gallery:aitarot'),
    )
  records.push(
    db
      .prepare(
        `INSERT INTO mailbox(recipient,subject,body,link,unsubscribe,created)
    SELECT c.email,?,r.body,?,c.unsubscribe,r.created FROM comments c JOIN comments r ON r.parent=c.id WHERE r.id=2`,
      )
      .bind('《无人欣赏的意义》有了新回复', pages['work:014'].path + '#comment-2'),
    db.prepare('UPDATE comments SET notified=1 WHERE id=2'),
  )
  await db.batch(records)
}
