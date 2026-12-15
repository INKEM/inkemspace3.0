import { visit } from 'unist-util-visit'

// Inspect the rendered tree after KaTeX, Mermaid and Shiki have transformed it.
export function rehypeFeatures() {
  return (tree, { data }) => {
    const features = { katex: false, shiki: false, mermaid: false }
    visit(tree, 'element', ({ properties }) => {
      const classes = properties?.className ?? properties?.class
      if (!classes) return
      for (const name of String(classes).split(/[\s,]+/)) {
        if (Object.hasOwn(features, name)) features[name] = true
      }
    })
    data.astro.frontmatter.features = features
  }
}
