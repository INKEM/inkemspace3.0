import { legacyPaths } from './src/legacy-redirects.mjs'

export const config = {
  headers: [
    {
      source: '/_astro/:path*',
      headers: [{ key: 'Cache-Control', value: 'public, max-age=31536000, immutable' }],
    },
    ...['fonts', 'ink', 'images'].map((folder) => ({
      source: `/${folder}/:path*`,
      headers: [
        { key: 'Cache-Control', value: 'public, max-age=86400, stale-while-revalidate=604800' },
      ],
    })),
  ],
  redirects: [
    ...Object.entries(legacyPaths).flatMap(([from, to]) => {
      // Old knowledge URLs may arrive decoded or with Chinese text, spaces and ampersands encoded.
      const encoded = encodeURI(from)
      const spellings = new Set([from, encoded, encoded.replaceAll('&', '%26')])

      return [...spellings].map((path) => ({
        source: `${path.replace(/[\\:+*?{}()]/g, '\\$&')}{/}?`,
        destination: encodeURI(to),
        statusCode: 301,
      }))
    }),
    { source: '/knowledge/:path*{/}?', destination: '/archives', statusCode: 301 },
  ],
}
