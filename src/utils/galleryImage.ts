import { getImage } from 'astro:assets'
import type { ImageMetadata } from 'astro'
import { getThumbnailUrl } from './image'

// 本地画作只在点开大图时加载原件。外链继续使用原有的 CDN 逻辑。
export async function galleryImage(url: string | ImageMetadata) {
  if (typeof url === 'string') return { url, thumbnail: getThumbnailUrl(url, 800, 1100) }
  const preview = await getImage({
    src: url,
    width: Math.min(url.width, 800),
    format: 'webp',
    quality: 85,
  })
  return { url: url.src, thumbnail: preview.src, width: url.width, height: url.height }
}
