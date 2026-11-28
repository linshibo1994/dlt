import type { GlobalThemeOverrides } from 'naive-ui'

/**
 * Naive UI 主题覆盖。
 * 颜色必须写十六进制字面量（Naive 需要计算 hover/pressed 派生色），
 * 数值与 src/styles/tokens.css 保持一致；改色请两处同步。
 */

const font =
  "-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif"

const light: GlobalThemeOverrides = {
  common: {
    primaryColor: '#17356B',
    primaryColorHover: '#1F4485',
    primaryColorPressed: '#10264F',
    primaryColorSuppl: '#17356B',
    infoColor: '#17356B',
    successColor: '#226B47',
    warningColor: '#8A6100',
    errorColor: '#C0182A',
    textColorBase: '#191A16',
    textColor1: '#191A16',
    textColor2: '#4A4C43',
    textColor3: '#66685E',
    textColorDisabled: '#8E8F86',
    bodyColor: '#F6F5F1',
    cardColor: '#F6F5F1',
    modalColor: '#F6F5F1',
    popoverColor: '#F6F5F1',
    tableColor: '#F6F5F1',
    inputColor: '#F6F5F1',
    actionColor: '#EFECE5',
    hoverColor: '#EFECE5',
    borderColor: '#A8A49A',
    dividerColor: '#C9C6BC',
    borderRadius: '2px',
    borderRadiusSmall: '2px',
    fontSize: '14px',
    fontFamily: font,
    fontFamilyMono:
      "'Plex Mono', ui-monospace, 'SF Mono', SFMono-Regular, Menlo, monospace",
    heightSmall: '26px',
    heightMedium: '32px',
    heightLarge: '40px',
    boxShadow1: '0 1px 0 #B9B6AC',
    boxShadow2: '0 12px 32px -12px rgba(25,26,22,.28)',
    boxShadow3: '0 12px 32px -12px rgba(25,26,22,.28)'
  },
  Button: { borderRadiusMedium: '2px', borderRadiusSmall: '2px', fontWeight: '500' },
  Input: { borderRadius: '2px', border: '1px solid #A8A49A' },
  DataTable: {
    borderRadius: '2px',
    thColor: '#F6F5F1',
    thTextColor: '#66685E',
    thFontWeight: '500',
    tdColor: '#F6F5F1',
    tdColorHover: '#EFECE5',
    borderColor: '#C9C6BC',
    thPaddingSmall: '7px 12px',
    tdPaddingSmall: '7px 12px'
  },
  Tabs: { tabFontWeightActive: '600', tabFontWeight: '500' },
  Tooltip: { borderRadius: '2px', padding: '6px 8px' },
  Modal: { borderRadius: '2px' },
  Drawer: { borderRadius: '0' },
  Select: { peers: { InternalSelection: { borderRadius: '2px' } } },
  Message: { borderRadius: '2px', padding: '8px 14px' }
}

const dark: GlobalThemeOverrides = {
  common: {
    primaryColor: '#8FA9DC',
    primaryColorHover: '#A5BBE6',
    primaryColorPressed: '#7A96CE',
    primaryColorSuppl: '#8FA9DC',
    infoColor: '#8FA9DC',
    successColor: '#7FB89A',
    warningColor: '#D8B45A',
    errorColor: '#E86A73',
    textColorBase: '#F2F1EA',
    textColor1: '#F2F1EA',
    textColor2: '#C2C4B8',
    textColor3: '#8E9187',
    textColorDisabled: '#6A6D64',
    bodyColor: '#191B17',
    cardColor: '#191B17',
    modalColor: '#191B17',
    popoverColor: '#191B17',
    tableColor: '#191B17',
    inputColor: '#191B17',
    actionColor: '#1F221D',
    hoverColor: '#1F221D',
    borderColor: '#43483E',
    dividerColor: '#2E322B',
    borderRadius: '2px',
    borderRadiusSmall: '2px',
    fontSize: '14px',
    fontFamily: font,
    fontFamilyMono:
      "'Plex Mono', ui-monospace, 'SF Mono', SFMono-Regular, Menlo, monospace",
    heightSmall: '26px',
    heightMedium: '32px',
    heightLarge: '40px',
    boxShadow1: '0 1px 0 #000',
    boxShadow2: '0 12px 32px -12px rgba(0,0,0,.7)',
    boxShadow3: '0 12px 32px -12px rgba(0,0,0,.7)'
  },
  Button: { borderRadiusMedium: '2px', borderRadiusSmall: '2px', fontWeight: '500' },
  Input: { borderRadius: '2px', border: '1px solid #43483E' },
  DataTable: {
    borderRadius: '2px',
    thColor: '#191B17',
    thTextColor: '#8E9187',
    thFontWeight: '500',
    tdColor: '#191B17',
    tdColorHover: '#1F221D',
    borderColor: '#2E322B',
    thPaddingSmall: '7px 12px',
    tdPaddingSmall: '7px 12px'
  },
  Tabs: { tabFontWeightActive: '600', tabFontWeight: '500' },
  Tooltip: { borderRadius: '2px', padding: '6px 8px' },
  Modal: { borderRadius: '2px' },
  Drawer: { borderRadius: '0' },
  Select: { peers: { InternalSelection: { borderRadius: '2px' } } },
  Message: { borderRadius: '2px', padding: '8px 14px' }
}

export const naiveThemeOverrides = { light, dark } as const

export function overridesFor(theme: 'light' | 'dark'): GlobalThemeOverrides {
  return theme === 'dark' ? dark : light
}