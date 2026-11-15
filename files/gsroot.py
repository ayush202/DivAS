"""Find the 2DGS code and put it on sys.path."""                      
import os                                                             
import sys                                                            
                                                                    
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GS_ROOT = os.path.join(REPO_ROOT, '2d-gaussian-splatting')    
                                                                    
                                                                    
def addGsToPath():                                                    
    """Add the 2DGS root to sys.path once and return it. GS2D_ROOT overrides the bundled copy."""
    gsRoot = os.path.abspath(os.environ.get('GS2D_ROOT', DEFAULT_GS_ROOT))
    if not os.path.isdir(os.path.join(gsRoot, 'gaussian_renderer')):  
        raise ImportError(f"2DGS code not found at {gsRoot}. "        
                        f"Set GS2D_ROOT to your 2d-gaussian-splatting folder.")
    if gsRoot not in sys.path:                                        
        sys.path.insert(0, gsRoot)                                    
    return gsRoot