const S = { viewBox: "0 0 24 24", width: 18, height: 18, "aria-hidden": true };

export const PlayIcon = () => (
  <svg {...S}><path d="M7 4.5v15l12.5-7.5z" fill="currentColor" /></svg>
);
export const PauseIcon = () => (
  <svg {...S}>
    <rect x="6" y="4.5" width="4" height="15" rx="1" fill="currentColor" />
    <rect x="14" y="4.5" width="4" height="15" rx="1" fill="currentColor" />
  </svg>
);
export const NextIcon = () => (
  <svg {...S}>
    <path d="M6 5v14l9-7z" fill="currentColor" />
    <rect x="16" y="5" width="2.5" height="14" rx="1" fill="currentColor" />
  </svg>
);
export const PrevIcon = () => (
  <svg {...S}>
    <path d="M18 5v14l-9-7z" fill="currentColor" />
    <rect x="5.5" y="5" width="2.5" height="14" rx="1" fill="currentColor" />
  </svg>
);
export const RestartIcon = () => (
  <svg {...S} fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
    <path d="M4 12a8 8 0 1 0 2.4-5.7" />
    <path d="M4 4v4.5h4.5" />
  </svg>
);
export const DiceIcon = () => (
  <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
    <rect x="4" y="4" width="16" height="16" rx="3" />
    <circle cx="9" cy="9" r="1.2" fill="currentColor" />
    <circle cx="15" cy="15" r="1.2" fill="currentColor" />
    <circle cx="15" cy="9" r="1.2" fill="currentColor" />
    <circle cx="9" cy="15" r="1.2" fill="currentColor" />
  </svg>
);
