---
name: 一杯为品
description: 读一句原文，或从目录里选一篇。
colors:
  red: '#B72E1B'
  ruby: '#ca3521'
  deep: '#8e1b0b'
  paper: '#FCFAF5'
  ink: '#201E19'
  sub: '#706B61'
  rule: '#D9D3C9'
  shade: '#F4EFE6'
typography:
  headline:
    fontFamily: "Page, 'Noto Serif CJK SC', 'Songti SC', 'STSong', 'Early Summer Serif', SimSun, serif"
    fontSize: 'clamp(35px, 4vw, 45px)'
    fontWeight: 600
    lineHeight: 1.4
    letterSpacing: '0.04em'
  excerpt:
    fontFamily: "Page, 'Noto Serif CJK SC', 'Songti SC', 'STSong', 'Early Summer Serif', SimSun, serif"
    fontSize: 'clamp(30px, 2.4vw, 37px)'
    fontWeight: 600
    lineHeight: 1.62
    letterSpacing: '0.04em'
  body:
    fontFamily: "Page, 'Noto Serif CJK SC', 'Songti SC', 'STSong', 'Early Summer Serif', SimSun, serif"
    fontSize: '18.5px'
    fontWeight: 400
    lineHeight: 2.02
    letterSpacing: '0.025em'
  date:
    fontFamily: "'Noto Sans CJK SC', 'PingFang SC', 'Microsoft Yahei', sans-serif"
    fontSize: '14px'
    fontWeight: 400
    lineHeight: 1.8
    letterSpacing: '0.065em'
spacing:
  control: '12px'
  label: '18px'
  section: '36px'
components:
  navigation:
    textColor: '{colors.ink}'
    padding: '7px 0'
  filter-current:
    textColor: '{colors.red}'
    padding: '6px 0'
  search:
    width: '240px'
    padding: '9px 0'
  theme:
    textColor: '{colors.sub}'
    padding: '7px 0'
  source:
    textColor: '{colors.red}'
  article:
    width: '698px'
    typography: '{typography.body}'
    textColor: '{colors.ink}'
    backgroundColor: '{colors.paper}'
---

# Design System: 一杯为品

## Overview

**Creative North Star: "一本有手写刊头的选集"**

读者从摘句听见作者的口吻，也能按系列、篇名和日期找文章。进入正文，留出整栏给文字。

**Key Characteristics:**

- 手写刊头与宋体正文
- 象牙白纸底、墨字和朱红标记
- 作品图标随篇名重复出现

## Colors

朱红标出链接、当前项和焦点。引号与篇末圆点用亮朱红，出处在悬停时用深红。灰褐色用于日期，细线分隔目录行，淡底提示悬停和焦点。深色模式沿用这些分工，按 `src/config.json` 和 `src/styles/paper.css` 切换。

## Typography

Page 是本地的思源宋体（Noto Serif CJK SC）子集。篇名与摘句用半粗体，正文用常规体，相邻段落留出 1.04em。手机正文用 17px，行高 1.92。日期用无衬线等宽数字。

## Layout

选读左文右图，目录每行对齐篇名、系列和日期，正文居中，最宽 698px。屏宽不超过 690px 时，图移到摘句右下方，系列和日期排在篇名下，正文两侧各留 22px。屏宽不超过 370px 时，正文边距缩至 18px。

## Elevation & Depth

选读靠留白分篇，目录用细线分行。两处都不用卡片投影。

## Shapes

站名使用作者提供的「一杯為品」原图 `public/ink/logotype.png`，深色模式下反白显示。作品图标沿用 240 × 200 的画布，以墨线和几何色块构图。小圆点标记当前栏目和篇末。

## Components

- **导航和筛选**　当前项用朱红字和左侧圆点，键盘焦点用外扩 6px 的 2px 轮廓。
- **选读**　摘句、出处和图标合为一个链接。悬停或聚焦时箭头右移、图标微转。开启减少动效后保留静态反馈。
- **全站编号**　首页出处和详情页篇名前用朱红色 Nº 与三位数字。全部目录保留数字，桌面端置于图标左侧，手机端移到篇名下方。
- **专栏编号**　用 Bodoni Moda 排两位浅色数字，详情页衬在几何插画后方，全部目录衬在专栏名后方。筛选到单个专栏时，左侧放大专栏号，篇名下方保留全站编号。手机上全部目录将专栏名和编号并排，筛选后把大号数字移到篇名右下方。
- **目录**　篇数和字数随筛选更新。搜索框用底线，聚焦时整框描红。系列和关键词可以同时筛选，空结果提供「查看全部」。
- **章节导航**　长文左侧按标题层级排目录，朱红圆点和文字标记当前章节。窄屏从阅读栏打开侧边目录。
- **作者头像**　关于页保留原彩色头像，以细圆框和朱红点收边。页脚用小头像和署名链接到关于页。
- **页脚**　浅色、跟随系统和深色用文字按钮，当前项标红。

## Do's and Don'ts

- **Do** 保留原句分行，让长篇名自然换行。
- **Do** 在选读、目录与正文沿用同一篇作品的图标。
- **Don't** 用图标代替可读篇名，或只靠颜色区分当前栏目。
