import { getDefaultStore } from 'jotai/vanilla'
import { themeAtom } from '@/store/theme'
import { changePageTheme } from '@/utils/theme'

const root = document.documentElement
const night = document.getElementById('inkmode')
const full = document.getElementById('enlarge')
function reflectTheme() {
  night.setAttribute('aria-pressed', String(root.dataset.theme === 'dark'))
}
reflectTheme()
new MutationObserver(reflectTheme).observe(root, {
  attributes: true,
  attributeFilter: ['data-theme'],
})
night.hidden = false
night.onclick = () => {
  const theme = root.dataset.theme === 'dark' ? 'light' : 'dark'
  getDefaultStore().set(themeAtom, theme)
  changePageTheme(theme)
}
full.hidden = !document.fullscreenEnabled || !root.requestFullscreen
full.onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen()
    else await root.requestFullscreen()
  } catch {
    full.hidden = true
  }
}
document.addEventListener('fullscreenchange', () => {
  full.title = document.fullscreenElement ? '退出浏览器全屏' : '浏览器全屏'
  full.setAttribute('aria-label', full.title)
})
