const S = ({ size = 20, children, ...rest }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
    stroke="currentColor" strokeWidth={2} strokeLinecap="round"
    strokeLinejoin="round" aria-hidden="true" {...rest}>
    {children}
  </svg>
)

export const Search = (p) => <S {...p}><circle cx={11} cy={11} r={7}/><path d="m21 21-4.3-4.3"/></S>
export const Play = ({ size=20, ...p }) => <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" {...p}><polygon points="6 4 20 12 6 20 6 4"/></svg>
export const Pause = ({ size=20, ...p }) => <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" {...p}><rect x={6} y={4} width={4} height={16} rx={1}/><rect x={14} y={4} width={4} height={16} rx={1}/></svg>
export const Upload = (p) => <S {...p}><path d="M12 16V4"/><path d="m7 9 5-5 5 5"/><path d="M4 17v2a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-2"/></S>
export const UploadCloud = (p) => <S {...p}><path d="M12 18v-6"/><path d="m9 15 3-3 3 3"/><path d="M20 16.6A5 5 0 0 0 18 7h-1.3A8 8 0 1 0 4 15.2"/></S>
export const Film = (p) => <S {...p}><rect x={3} y={4} width={18} height={16} rx={2}/><path d="M3 9h18M3 15h18M9 4v16M15 4v16"/></S>
export const Clock = (p) => <S {...p}><circle cx={12} cy={12} r={9}/><path d="M12 7v5l3 2"/></S>
export const Scissors = (p) => <S {...p}><circle cx={6} cy={6} r={3}/><circle cx={6} cy={18} r={3}/><line x1={20} y1={4} x2={8.12} y2={15.88}/><line x1={14.47} y1={14.48} x2={20} y2={20}/><line x1={8.12} y1={8.12} x2={12} y2={12}/></S>
export const Sparkles = (p) => <S {...p}><path d="M12 3l1.6 4.6L18 9l-4.4 1.4L12 15l-1.6-4.6L6 9l4.4-1.4z"/><path d="M19 14l.8 2.2L22 17l-2.2.8L19 20l-.8-2.2L16 17l2.2-.8z"/></S>
export const X = (p) => <S {...p}><path d="M18 6 6 18"/><path d="m6 6 12 12"/></S>
export const Check = (p) => <S {...p}><path d="M20 6 9 17l-5-5"/></S>
export const CircleCheck = (p) => <S {...p}><circle cx={12} cy={12} r={9}/><path d="m9 12 2 2 4-4"/></S>
export const Sliders = (p) => <S {...p}><line x1={4} y1={6} x2={20} y2={6}/><line x1={4} y1={12} x2={20} y2={12}/><line x1={4} y1={18} x2={20} y2={18}/><circle cx={9} cy={6} r={2}/><circle cx={15} cy={12} r={2}/><circle cx={8} cy={18} r={2}/></S>
export const ChevronRight = (p) => <S {...p}><path d="m9 6 6 6-6 6"/></S>
export const ChevronDown = (p) => <S {...p}><path d="m6 9 6 6 6-6"/></S>
export const Volume = (p) => <S {...p}><path d="M11 5 6 9H2v6h4l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M19 5a9 9 0 0 1 0 14"/></S>
export const ArrowUp = (p) => <S {...p}><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></S>
export const Trash = (p) => <S {...p}><path d="M3 6h18"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></S>
export const Plus = (p) => <S {...p}><path d="M12 5v14"/><path d="M5 12h14"/></S>
export const Alert = (p) => <S {...p}><path d="m21.7 18-8-14a2 2 0 0 0-3.4 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3z"/><line x1={12} y1={9} x2={12} y2={13}/><line x1={12} y1={17} x2={12} y2={17.01}/></S>
export const List = (p) => <S {...p}><line x1={8} y1={6} x2={21} y2={6}/><line x1={8} y1={12} x2={21} y2={12}/><line x1={8} y1={18} x2={21} y2={18}/><line x1={3} y1={6} x2={3.01} y2={6}/><line x1={3} y1={12} x2={3.01} y2={12}/><line x1={3} y1={18} x2={3.01} y2={18}/></S>
export const Gauge = (p) => <S {...p}><path d="m12 14 4-4"/><path d="M3.3 17a9 9 0 1 1 17.4 0"/></S>
export const Database = (p) => <S {...p}><ellipse cx={12} cy={5} rx={9} ry={3}/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></S>
export const Maximize = (p) => <S {...p}><path d="M8 3H5a2 2 0 0 0-2 2v3"/><path d="M21 8V5a2 2 0 0 0-2-2h-3"/><path d="M3 16v3a2 2 0 0 0 2 2h3"/><path d="M16 21h3a2 2 0 0 0 2-2v-3"/></S>
export const Grid = (p) => <S {...p}><rect x={3} y={3} width={7} height={7}/><rect x={14} y={3} width={7} height={7}/><rect x={3} y={14} width={7} height={7}/><rect x={14} y={14} width={7} height={7}/></S>
export const RefreshCw = (p) => <S {...p}><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M3 21v-5h5"/></S>
export const LogOut = (p) => <S {...p}><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1={21} y1={12} x2={9} y2={12}/></S>
