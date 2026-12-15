"""Read plain images in a separate process without importing simulator modules."""
import json
from pathlib import Path
import sys

import cv2
from grid import fuse, survey

cv2.setNumThreads(1)
directory, src, dst = sys.argv[1:]
views = [survey(cv2.imread(str(Path(directory)/f"{k}.png")), k) for k in range(5)]
output = fuse(views)
print(json.dumps({k: output[k] for k in (src,dst)}, default=lambda a:a.tolist()))
