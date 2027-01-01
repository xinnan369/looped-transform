"""Offline interpreter shim: prioritize the selected PyTorch, reuse approved cached imaging utilities."""
import importlib, os, sys
from pathlib import Path
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root)]
def main():
    p=os.getenv('LC060A_COMPAT_SITE')
    if p:
        if not Path(p).is_dir():raise FileNotFoundError('offline imaging/scientific site missing')
        sys.path.insert(0,p)
        try:import PIL, PIL.Image
        finally:sys.path.remove(p)
        sys.path.append(p)
    os.environ.update(HF_HUB_OFFLINE='1',TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',PYTHONDONTWRITEBYTECODE='1')
    def offline(event,args):
        if event=='socket.connect' and len(args)>1 and isinstance(args[1],tuple):
            raise PermissionError('LC060A is strictly offline')
    sys.addaudithook(offline)
    mod=sys.argv.pop(1)
    if mod=='pytest':
        if os.getenv('LC060A_TEST_SITE'):sys.path.append(os.environ['LC060A_TEST_SITE'])
        os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
        import pytest
        raise SystemExit(pytest.main(sys.argv[1:]))
    importlib.import_module('scripts.'+mod).main()
if __name__=='__main__':main()
