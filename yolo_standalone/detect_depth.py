#!/usr/bin/env python3
"""Aligned RGB-D detection with camera optical-frame XYZ."""
import sys
from detect import main
if __name__ == '__main__':
    if '--color-only' in sys.argv:
        raise SystemExit('深度入口不接受 --color-only，请使用 detect_rgb.py')
    if any(a == '--image' or a.startswith('--image=') for a in sys.argv) and not all(any(a == flag or a.startswith(flag+'=') for a in sys.argv) for flag in ['--depth-npy','--intrinsics']):
        raise SystemExit('离线深度检测需要 --image、--depth-npy、--intrinsics 三项')
    main()
