#!/usr/bin/env python3
"""RGB detection with pixel centres."""
import sys
from detect import main
if __name__ == '__main__':
    sys.argv.insert(1, '--color-only')
    main()
