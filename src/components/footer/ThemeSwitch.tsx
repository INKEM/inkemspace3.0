import { themeAtom } from '@/store/theme'
import { useAtom } from 'jotai'

export function ThemeSwitch() {
  const [theme, setTheme] = useAtom(themeAtom)

  const modes = { light: '浅色', system: '跟随系统', dark: '深色' } as const
  return (
    <div className="theme-choices" role="group" aria-label="页面主题">
      {(Object.keys(modes) as (keyof typeof modes)[]).map((mode) => (
        <button
          key={mode}
          type="button"
          aria-pressed={theme === mode}
          onClick={() => setTheme(mode)}
        >
          {modes[mode]}
        </button>
      ))}
    </div>
  )
}
