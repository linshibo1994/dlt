export interface SegOption {
  label: string
  value: string
  hint?: string
}

export interface NavItem {
  to: string
  label: string
  hint: string
  kbd?: string
}

/** 自绘图标集（票根风格，方头方角） */
export type IconName =
  | 'workbench'
  | 'predict'
  | 'verify'
  | 'data'
  | 'lab'
  | 'settings'
  | 'search'
  | 'menu'
  | 'refresh'
  | 'sun'
  | 'moon'
  | 'auto'
