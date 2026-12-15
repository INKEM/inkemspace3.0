import { input, select } from '@inquirer/prompts'
import fs from 'fs'
import path from 'path'
import { isFileNameSafe } from './utils.js'
import { legacyPaths } from '../src/legacy-redirects.mjs'

const registry = './src/work-numbers.json'
const readNumbers = () => JSON.parse(fs.readFileSync(registry, 'utf8'))

function getNoteFullPath(fileName) {
  return path.join('./src/content/notes', `${fileName}.md`)
}

const fileName = await input({
  message: '请输入文件名称',
  validate: (value) => {
    if (!isFileNameSafe(value)) {
      return '文件名只能包含字母、数字和连字符'
    }
    const fullPath = getNoteFullPath(value)
    if (fs.existsSync(fullPath)) {
      return `${fullPath} 已存在`
    }
    if (Object.hasOwn(readNumbers(), value) || Object.hasOwn(legacyPaths, `/notes/${value}`)) {
      return '这个地址曾被使用，请换一个文件名'
    }
    return true
  },
})

const title = await input({
  message: '请输入作品标题',
})

const series = await select({
  message: '选择作品系列',
  choices: ['杂记', '迷思', '漫谈', '我', '特殊'].map((value) => ({ value })),
})

const content = `---
title: ${JSON.stringify(title)}
series: ${series}
date: ${new Date().toISOString()}
tags: []
draft: false
---
`

const fullPath = getNoteFullPath(fileName)
const numbers = readNumbers()
const serial = Math.max(0, ...Object.values(numbers)) + 1
numbers[fileName] = serial
fs.writeFileSync(fullPath, content, { flag: 'wx' })
fs.writeFileSync(registry, JSON.stringify(numbers, null, 2) + '\n')
console.log(`${fullPath} 创建成功，作品编号 Nº ${String(serial).padStart(3, '0')}`)
