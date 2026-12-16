// 各部分按这里的次序编排，保留不可考的原始日期。调整篇序不会改变网址。
type Manuscript = {
  slug: string
  title: string
  date: string
  hint?: string
  kind: 'verse' | 'shi' | 'ci' | 'prose' | 'fiction' | 'drama' | 'suite' | 'group'
}

export const sections = {
  preface: '卷首',
  main: '正编',
  unfinished: '未竟',
  playful: '戏作',
  gifts: '友人赠作',
} as const

function section(part: keyof typeof sections, manuscripts: Manuscript[]) {
  return manuscripts.map((work, i) => ({
    ...work,
    part,
    author: part === 'gifts' ? '徐陌筱' : '一杯为品',
    number: part === 'preface' ? '' : String(i + 1).padStart(2, '0'),
    href: part === 'playful' ? `/lanshan/playful/#${work.slug}` : `/lanshan/${work.slug}/`,
  }))
}
export type Entry = ReturnType<typeof section>[number]

export function dateLabel(date: string) {
  return date === '2018/9.??.??' ? '2018 或 2019 年' : date.split('.?')[0]
}

export const preface = section('preface', [
  { slug: 'preface', title: '【阑珊处】序', date: '2023.01.19', kind: 'verse' },
])

export const main = section('main', [
  { slug: 'huazhichan-1', title: '卜算子·花枝颤（其一）', date: '2019.07.17', kind: 'ci' },
  { slug: 'wuzhi', title: '无知', date: '2019.??.??', kind: 'shi' },
  { slug: 'suye', title: '苏夜行', date: '2020.07.05', kind: 'shi' },
  { slug: 'jinjing', title: '莺啼序·金泾怀古（节选半阕格式）', date: '2020.07.??', kind: 'prose' },
  { slug: 'mengyouxian', title: '梦游仙·镇魂歌（毕业回首）', date: '2020.07.17', kind: 'prose' },
  { slug: 'huazhichan-2', title: '卜算子·花枝颤（其二）', date: '2020.07.21', kind: 'ci' },
  { slug: 'jiashi', title: '假诗', date: '2020.08.05', kind: 'shi' },
  { slug: 'sports-2020', title: '校运会诗三篇', date: '2020.09.26', kind: 'suite' },
  { slug: 'xu-jun', title: '为徐君遣情作赋', date: '2020.09.30', kind: 'prose' },
  { slug: 'mid-autumn', title: '中秋·国庆 三行情书二首', date: '2020.10.01', kind: 'shi' },
  { slug: 'xing', title: '行', date: '2020.10.05', kind: 'shi' },
  { slug: 'zhixu', title: '昤昽十二章之三·知序（锁码诗）', date: '2020.10.24', kind: 'shi' },
  { slug: 'plum', title: '梅花话谭', date: '2021.04.03', kind: 'prose' },
  { slug: 'flight', title: '飞行', date: '2021.09.20', kind: 'fiction' },
  { slug: 'zhongqiu', title: '江城子·中秋', date: '2021.09.21', kind: 'ci' },
  { slug: 'matches', title: '卖火柴的小女孩', date: '2021.09.30', kind: 'fiction' },
  { slug: 'perpetual-motion', title: '永动机', date: '2021.10.09', kind: 'fiction' },
  { slug: 'shouxu', title: '鹊桥仙·寿序（致江君）', date: '2022.03.01', kind: 'ci' },
  { slug: 'sunset', title: '夕阳·信仰', date: '2022.08.02', kind: 'verse' },
  { slug: 'landscape', title: '山水', date: '2022.08.21', kind: 'verse' },
  { slug: 'zhongqiu-yesi', title: '江城子·中秋夜思君', date: '2022.09.10', kind: 'ci' },
  { slug: 'sports-2022', title: '无题（2022校运会）', date: '2022.09.24', kind: 'verse' },
  { slug: 'autumn-night', title: '秋夜', date: '2022.10.01', kind: 'verse' },
  { slug: 'moon', title: '月亮不是无情客', date: '2022.10.02', kind: 'verse' },
  { slug: 'years', title: '岁月', date: '2022.10.23', kind: 'verse' },
  { slug: 'huaqiandu', title: '花千渡', date: '2022.11.12', kind: 'shi' },
  { slug: 'tide', title: '潮', date: '2022.11.19', kind: 'verse' },
  { slug: 'wuti', title: '无题', date: '2022.11.??', kind: 'shi' },
  { slug: 'spring-1', title: '春天（一）', date: '2022.12.22', kind: 'verse' },
  { slug: 'spring-2', title: '春天（二）', date: '2022.12.22', kind: 'verse' },
  { slug: 'seventeen', title: '十七岁的挽歌', date: '2023.01.17', kind: 'verse' },
  { slug: 'zeng-zhang-jun', title: '诉衷情·赠张君', date: '2023.04.11', kind: 'ci' },
  { slug: 'zuigaolou', title: '醉高楼', date: '2025.03.01', kind: 'ci' },
  { slug: 'shifeng', title: '西江月·始丰湖夜游', date: '2025.08.21', kind: 'ci' },
])

export const unfinished = section('unfinished', [
  { slug: 'moon-tragedy', title: '月亮悲剧（废稿）', date: '2018/9.??.??', kind: 'drama' },
  { slug: 'shaoguang', title: '无题（废稿）', date: '2019.??.??', kind: 'shi', hint: '四言诗' },
  {
    slug: 'manzhushahua',
    title: '无题（废稿）',
    date: '2020.09.??',
    kind: 'verse',
    hint: '另赋歌词',
  },
])

export const playful = section('playful', [
  { slug: 'friends', title: '假如朋友欺骗了你', date: '2017.??.??', kind: 'verse' },
  { slug: 'jueju', title: '绝句', date: '2022.08.01', kind: 'shi' },
  { slug: 'nanshou', title: '难受', date: '2022.12.26', kind: 'shi' },
])

export const gifts = section('gifts', [
  { slug: 'yongyule', title: '永遇乐·辛丑寿望平津', date: '2022.01.16', kind: 'ci' },
  { slug: 'gift-wuti', title: '无题', date: '2023.12.04', kind: 'shi' },
  { slug: 'wang-gong', title: '与王公十三首', date: '2025.01.17', kind: 'group' },
])
export const entries = [...preface, ...main, ...unfinished, ...playful, ...gifts]
export const stories = main.filter((entry) => entry.kind === 'fiction')
