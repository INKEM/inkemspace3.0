import { fields, trails } from '../data/thoughts.js'

export function inAtlas(note) {
  return !note.data.draft && note.slug !== '3'
}

// 只取现有段落中的原文。段落编辑后找不到依据时，宁可撤下这条提炼。
function evidence(paragraphs, cues) {
  const found = cues.map((cue) => paragraphs.find((p) => p.text.includes(cue)))
  if (found.some((p) => !p)) return null
  return [...new Set(found)]
}

// 没有精读的新文章只提供原文线索，不根据词频替作者推断结论。
function candidates(work) {
  if (work.note.data.series === '迷思') return []
  // 科研文章与大创纪实只用精读条目，避免把局部技术问题自动补回地图。
  if (work.note.data.tags?.includes('科研') || work.note.slug === 'amphibious-robot-project')
    return []
  const result = []
  for (const p of work.paragraphs) {
    for (const s of p.text.split(/(?<=[。！？])/u)) {
      const title = s.trim()
      if (title.length < 14 || title.length > 56 || /[“”]/.test(title)) continue
      if (
        !/为什么|究竟|是否|意味着|之所以|并不等于|取决于|未必|并不意味着|越.+越|只有.+才|一旦.+就|我意识到|我认为/.test(
          title,
        )
      )
        continue
      const group = fields.findIndex((f) => f.terms.some((word) => title.includes(word)))
      result.push({
        id: 'line-' + work.serial + '-' + p.id,
        group,
        kind: '原文线索',
        title,
        work,
        sources: [p],
        related: [],
      })
      break
    }
  }
  return result
}

export function indexThoughts(works) {
  const bySlug = new Map(works.map((w) => [w.note.slug, w]))
  const byId = new Map()
  const covered = new Set()
  const ideas = []
  for (const [group, field] of fields.entries()) {
    for (const [id, slug, kind, title, ...cues] of field.entries) {
      if (byId.has(id)) throw new Error('思想标识重复 ' + id)
      const work = bySlug.get(slug)
      if (!work) continue
      const sources = evidence(work.paragraphs, cues)
      if (!sources) {
        console.warn('思想空间未找到原文，跳过 ' + slug + ' / ' + id)
        continue
      }
      const idea = { id, group, kind, title, work, sources, related: [] }
      byId.set(id, idea)
      covered.add(work)
      ideas.push(idea)
    }
  }
  for (const [a, b, why] of trails) {
    const left = byId.get(a),
      right = byId.get(b)
    if (!left || !right) continue
    left.related.push({ target: right, why })
    right.related.push({ target: left, why })
  }
  for (const work of works) if (!covered.has(work)) ideas.push(...candidates(work))
  return ideas
}
