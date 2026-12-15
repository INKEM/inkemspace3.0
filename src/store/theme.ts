import { getLocalTheme } from '@/utils/theme'
import { atom } from 'jotai'

export const themeAtom = atom(import.meta.env.SSR ? 'system' : getLocalTheme())
