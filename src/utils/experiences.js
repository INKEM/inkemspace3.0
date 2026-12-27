import { epochs, memories, threads } from '../data/experiences.js'

// 每段往事有自己的时间表述。发文日期只用作出处，不拿来替代发生日。
export function indexExperiences(works, records = memories) {
  const notes = new Map(works.map((work) => [work.note.slug, work]))
  const used = new Set()
  return records.map((entry) => {
    if (used.has(entry.id)) throw new Error('经历标识重复 ' + entry.id)
    used.add(entry.id)
    const references = entry.sources.map(([slug, cue]) => {
      const work = notes.get(slug)
      const hits = work?.paragraphs.filter((p) => p.text.includes(cue))
      if (!work || hits.length !== 1)
        throw new Error('经历原文无法唯一定位 ' + entry.id + ' / ' + slug + ' / ' + cue)
      return { slug, title: work.title, date: work.date, url: work.url + '#' + hits[0].id }
    })
    if (!references.length) throw new Error('经历没有出处 ' + entry.id)
    return {
      ...entry,
      references: references.filter((p, i) => references.findIndex((u) => u.url === p.url) === i),
    }
  })
}

export function timeline() {
  // 按阅读段落排布；同一栏的相对位置不能解释成等距日历。
  const chapters = epochs.flatMap((g) =>
    g.slots.flatMap(([label, ...ids]) => ids.map((id) => [id, { epoch: g.id, label }])),
  )
  const lookup = new Map(chapters)
  if (lookup.size !== memories.length || chapters.length !== lookup.size)
    throw new Error('经历必须且只能入谱一次')
  return memories.map(({ id, short, when, kind, also }) => {
    if (!lookup.has(id) || also?.some((other) => !lookup.has(other)))
      throw new Error('经历引用缺失 ' + id)
    return {
      id,
      short,
      when,
      kind,
      also,
      ...lookup.get(id),
      paths: threads.filter((r) => r.sequence.includes(id)).map((r) => r.id),
    }
  })
}
