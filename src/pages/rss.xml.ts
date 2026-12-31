import type { APIContext } from 'astro'
import rss from '@astrojs/rss'
import { poems } from '@/data/volume-02'
import { manuscript } from '@/utils/lanshan'
import { site } from '@/config.json'
import { getLegacyEssayPath, getNewestPosts, getNoteExcerpt, getSortedNotes } from '@/utils/content'

// Keep identifiers stable for subscribers, even when the canonical host or path changes.
function guid(path: string) {
  const id = new URL(`${path}/`, 'https://inkem.space').href.replaceAll('&', '&amp;')
  return `<guid isPermaLink="true">${id}</guid>`
}

export async function GET(context: APIContext) {
  const [posts, notes] = await Promise.all([getNewestPosts(), getSortedNotes()])

  const items = [
    ...poems
      .filter((work) => !work.reprint)
      .map((work) => ({
        link: work.href,
        customData: guid(work.href.slice(0, -1)),
        title: work.hint ? `${work.title}（${work.hint}）` : work.title,
        pubDate: new Date(work.date.replaceAll('.', '-')),
        description: manuscript(work).split('\n')[0],
      })),
    ...posts.map((post) => ({
      link: `/posts/${post.slug}`,
      customData: guid(`/posts/${post.slug}`),
      title: post.data.title,
      pubDate: post.data.date,
      description: post.data.summary,
    })),
    ...notes.map((note) => {
      const oldPath = getLegacyEssayPath(note.slug)
      return {
        link: `/notes/${note.slug}`,
        title: note.data.title,
        pubDate: note.data.date,
        description: getNoteExcerpt(note),
        customData: guid(oldPath ?? `/notes/${note.slug}`),
      }
    }),
  ].sort((a, b) => b.pubDate.valueOf() - a.pubDate.valueOf())

  return rss({
    title: site.title,
    description: site.description,
    site: context.site!,
    items,
    customData: `<language>${site.lang}</language>`,
  })
}
