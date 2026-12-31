import { second, section } from '../collections'

// 依卷内次序排。迁入的旧作不再投递 RSS。
export const poems = section(second, 'main', [
  { slug: 'zuigaolou', title: '醉高楼', date: '2025.03.01', kind: 'ci', reprint: true },
  { slug: 'shifeng', title: '西江月·始丰湖夜游', date: '2025.08.21', kind: 'ci', reprint: true },
  { slug: 'linjiangxian', title: '临江仙', hint: '中华新韵', date: '2026.12.31', kind: 'ci' },
])
