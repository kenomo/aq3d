import sys
import os


pointcept_path = os.path.join(os.path.dirname(__file__), 'pointcept')
if pointcept_path not in sys.path:
    sys.path.insert(0, pointcept_path)