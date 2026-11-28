import type { NavItem } from '@/components/ui/types'

/** 信息架构：4 个主入口 + 2 个次入口。顺序即用户一天的工作顺序。 */
export const primaryNav: NavItem[] = [
  { to: '/', label: '工作台', hint: '今日脉搏、最近一次运行、数据新鲜度', kbd: '1' },
  { to: '/predict', label: '预测', hint: '选算法、出号、看三层依据', kbd: '2' },
  { to: '/verify', label: '验证', hint: '用真实开奖回测，和随机基线对比', kbd: '3' },
  { to: '/data', label: '数据', hint: '开奖记录、频率、遗漏、走势', kbd: '4' }
]

export const secondaryNav: NavItem[] = [
  { to: '/lab', label: '实验室', hint: '批量压测、SSE 实时日志、中奖命中', kbd: '5' },
  { to: '/settings', label: '设置', hint: '主题、默认参数、缓存与诊断', kbd: ',' }
]

export const allNav: NavItem[] = [...primaryNav, ...secondaryNav]