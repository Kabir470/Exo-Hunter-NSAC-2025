import sys, os, types, json
print('--- Python Diagnostics ---')
print('Executable :', sys.executable)
print('Version    :', sys.version)
print('Platform   :', sys.platform)
print('\n--- importlib Module ---')
import importlib
print('importlib object repr:', importlib)
print('Has attr util:', hasattr(importlib, 'util'))
print('importlib file:', getattr(importlib, '__file__', '<builtin>'))
if hasattr(importlib, 'util'):
    print('importlib.util type:', type(importlib.util))
else:
    # Attempt to find conflicting module
    for p in sys.path:
        candidate = os.path.join(p, 'importlib.py')
        if os.path.exists(candidate):
            print('Found shadowing file:', candidate)

print('\n--- First 10 sys.path entries ---')
for p in sys.path[:10]:
    print('  ', p)

print('\n--- XGBoost Check ---')
try:
    import xgboost as xgb
    print('xgboost version:', getattr(xgb, '__version__', 'UNKNOWN'))
except Exception as e:
    print('xgboost import failed:', e)

print('\n--- Installed Key Packages (subset) ---')
subset = ['pandas','numpy','xgboost','scipy']
installed = {}
for name in subset:
    try:
        mod = __import__(name)
        installed[name] = getattr(mod, '__version__', 'UNKNOWN')
    except Exception as e:
        installed[name] = f'ERROR: {e}'
print(json.dumps(installed, indent=2))

print('\n--- Done ---')

