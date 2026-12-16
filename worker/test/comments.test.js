import test from 'node:test'
import assert from 'node:assert/strict'
import { runtime } from '../runtime.js'
const pages = { one: { title: '甲', path: '/a/' }, two: { title: '乙', path: '/b/' } }
const guest = {
  thread: 'one',
  name: '测试读者',
  email: 'test@example.invalid',
  body: '第一条',
  notify: true,
}

async function setup(t) {
  const app = await runtime(pages)
  t.after(() => app.dispose())
  async function call(path, options, status = 200) {
    const res = await app.request('/api/' + path, options)
    const data = await res.json()
    assert.equal(res.status, status, JSON.stringify(data))
    return data
  }
  const admin = (path, body, status) => call('admin/' + path, { admin: true, body }, status)
  const moderate = (id, action) => admin('moderate', { id, action })
  const list = () => call('comments?thread=one')
  const post = (body, status = 201, cookie = '') =>
    call('comments', { body: { ...guest, ...body }, cookie }, status)
  return { app, admin, moderate, list, post, call }
}
test('审核、浏览器信任与公开字段', async (t) => {
  const { app, admin, moderate, list, post, call } = await setup(t)
  await call('admin/inbox', {}, 401)
  await call('admin/moderate', { body: { id: 1, action: 'approved' } }, 401)
  const res = await app.request('/api/comments', {
    body: { ...guest, author: true, state: 'approved' },
  })
  const cookie = res.headers.get('set-cookie').split(';')[0]
  const item = await res.json()
  assert.equal(item.state, 'pending')
  assert.equal((await list()).items.length, 0)
  assert.equal((await admin('inbox')).mail.length, 1)
  await moderate(item.id, 'approved')
  const publicItem = (await list()).items[0]
  assert.deepEqual(Object.keys(publicItem).sort(), [
    'author',
    'body',
    'created',
    'id',
    'name',
    'parent',
    'pinned',
    'website',
  ])
  assert.equal(publicItem.author, 0)
  assert.equal((await post({ body: '新浏览器' })).state, 'pending')
  assert.equal((await post({ body: '同浏览器' }, 201, cookie)).state, 'approved')
  assert.equal((await post({ body: '换昵称', name: '测试二' }, 201, cookie)).state, 'pending')
  assert.equal(
    (await post({ body: '换邮箱', email: 'other@example.invalid' }, 201, cookie)).state,
    'pending',
  )
  assert.equal(
    (await post({ body: 'https://a https://b https://c' }, 201, cookie)).state,
    'pending',
  )
  await moderate(item.id, 'pin')
  assert.equal((await list()).items[0].id, item.id)
})
test('多层回复、撤回、邮件去重与退订', async (t) => {
  const { admin, moderate, list, post, call } = await setup(t)
  const { id } = await post({})
  await post({ parent: id, body: '不能回复待审' }, 409)
  await moderate(id, 'approved')
  await post({ thread: 'two', parent: id, body: '错误页面' }, 409)
  const reply = await admin('reply', { thread: 'one', parent: id, body: '来自博主' }, 201)
  assert.equal((await list()).items[0].author, 1)
  const note = (await admin('inbox')).mail[0]
  assert.equal(note.recipient, guest.email)
  await moderate(reply.id, 'hidden')
  await moderate(reply.id, 'approved')
  assert.equal((await admin('inbox')).mail.length, 2)
  await call('unsubscribe', { body: { token: note.unsubscribe } })
  await admin('reply', { thread: 'one', parent: id, body: '不再通知' }, 201)
  assert.equal((await admin('inbox')).mail.length, 2)
  const child = await post({ parent: reply.id, body: '三层回复' })
  await moderate(child.id, 'approved')
  assert.equal((await list()).items.length, 4)
  for (const action of ['hidden', 'spam', 'trash', 'pending']) {
    await moderate(id, action)
    assert.equal((await list()).items.length, 0)
  }
  await moderate(id, 'approved')
  assert.equal((await list()).items.length, 4)
  await admin('close', { thread: 'one', closed: true })
  await post({ body: '关闭后' }, 409)
  assert.equal((await list()).closed, true)
  await admin('close', { thread: 'one', closed: false })
  await post({ body: '重新开放' })
})
test('表单校验、保留署名、重复提交、限频', async (t) => {
  const { post } = await setup(t)
  await post({ thread: 'unknown' }, 404)
  for (const bad of [
    { email: 'abc' },
    { name: '一杯为品' },
    { body: '  ' },
    { website: 'javascript:alert(1)' },
    { company: 'robot' },
    { body: '长'.repeat(3001) },
  ])
    await post(bad, 400)
  await post({})
  await post({}, 409)
  for (let i = 0; i < 6; i++) await post({ body: String(i) })
  await post({ body: '过快' }, 429)
})

test('本地重启和作品改址保留评论与关闭状态', async (t) => {
  const { mkdtemp, rm } = await import('node:fs/promises')
  const { tmpdir } = await import('node:os')
  const { join } = await import('node:path')
  const dir = await mkdtemp(join(tmpdir(), 'inkem-comments-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const before = await runtime(pages, dir)
  try {
    assert.equal((await before.request('/api/comments', { body: guest })).status, 201)
    await before.request('/api/admin/close', { admin: true, body: { thread: 'one', closed: true } })
  } finally {
    await before.dispose()
  }
  const after = await runtime({ ...pages, one: { title: '甲改名', path: '/new/' } }, dir)
  try {
    const result = await (await after.request('/api/admin/inbox', { admin: true })).json()
    assert.equal(result.items[0].body, guest.body)
    assert.equal(result.threads[0].path, '/new/')
    assert.equal(result.threads[0].closed, 1)
    assert.equal(result.mail.length, 1)
  } finally {
    await after.dispose()
  }
})
