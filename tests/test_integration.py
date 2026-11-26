#!/usr/bin/env python
"""
Integration Test Script
Verifies all components are properly integrated
"""

import os
import json
import sys

def print_header(text):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")

def check_file_exists(path, description):
    if os.path.exists(path):
        print(f"✓ {description}")
        return True
    else:
        print(f"✗ {description} - NOT FOUND")
        print(f"  Expected: {path}")
        return False

def test_imports():
    """Test if all required Python packages are available"""
    print_header("Checking Python Dependencies")
    
    required = {
        'flask': 'Flask',
        'flask_cors': 'Flask-CORS',
        'joblib': 'joblib',
        'pandas': 'pandas',
        'numpy': 'numpy',
        'pymatgen': 'pymatgen',
        'matminer': 'matminer'
    }
    
    missing = []
    for module, name in required.items():
        try:
            __import__(module)
            print(f"✓ {name}")
        except ImportError:
            print(f"✗ {name} - NOT INSTALLED")
            missing.append(name)
    
    return len(missing) == 0, missing

def test_files():
    """Test if all integration files exist"""
    print_header("Checking Integration Files")
    
    base_path = os.path.dirname(os.path.abspath(__file__))
    
    files_to_check = {
        os.path.join(base_path, 'server.py'): 'Flask API Server',
        os.path.join(base_path, 'start_ui.py'): 'Startup Script',
        os.path.join(base_path, 'config.json'): 'Configuration File',
        os.path.join(base_path, 'stitch_ui', 'model_integration.js'): 'JavaScript Integration',
        os.path.join(base_path, 'stitch_ui', 'Property Prediction Dashboard', 'index.html'): 'Stitch UI Dashboard',
        os.path.join(base_path, 'final_models', 'pretrained_models', 'v5_base_models.pkl'): 'Base Models',
        os.path.join(base_path, 'final_models', 'pretrained_models', 'v5_model2_A.pkl'): 'Model A',
        os.path.join(base_path, 'final_models', 'pretrained_models', 'v5_meta_model.pkl'): 'Meta Model',
        os.path.join(base_path, 'final_models', 'pretrained_models', 'v5_mlp_models.pkl'): 'MLP Models',
        os.path.join(base_path, 'final_models', 'pretrained_models', 'v5_quantile_transformer.pkl'): 'Quantile Transformer',
    }
    
    all_exist = True
    for path, description in files_to_check.items():
        if not check_file_exists(path, description):
            all_exist = False
    
    return all_exist

def test_config():
    """Test configuration file"""
    print_header("Validating Configuration")
    
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')
    
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        print(f"✓ Configuration loaded successfully")
        print(f"\n  API Settings:")
        print(f"    - Host: {config.get('api', {}).get('host')}")
        print(f"    - Port: {config.get('api', {}).get('port')}")
        print(f"    - Debug: {config.get('api', {}).get('debug')}")
        print(f"\n  UI Settings:")
        print(f"    - Theme: {config.get('ui', {}).get('theme')}")
        print(f"    - Color Scheme: {config.get('ui', {}).get('color_scheme')}")
        
        return True
    except Exception as e:
        print(f"✗ Configuration error: {e}")
        return False

def test_html_integration():
    """Test if HTML has integration elements"""
    print_header("Checking HTML Integration")
    
    html_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'stitch_ui',
        'Property Prediction Dashboard',
        'index.html'
    )
    
    if not os.path.exists(html_path):
        print(f"✗ HTML file not found")
        return False
    
    with open(html_path, 'r', encoding='utf-8') as f:
        html_content = f.read()
    
    checks = {
        'id="cifInput"': 'CIF file input element',
        'id="predictBtn"': 'Predict button',
        'id="conductivityValue"': 'Conductivity display',
        'id="eaValue"': 'Activation Energy display',
        'id="tempSlider"': 'Temperature slider',
        'model_integration.js': 'JavaScript integration',
    }
    
    all_present = True
    for check, description in checks.items():
        if check in html_content:
            print(f"✓ {description}")
        else:
            print(f"✗ {description} - NOT FOUND")
            all_present = False
    
    return all_present

def main():
    print("\n" + "="*60)
    print("  MODEL-STITCH UI INTEGRATION TEST")
    print("="*60)
    
    results = {
        'Files': test_files(),
        'Config': test_config(),
        'HTML': test_html_integration(),
    }
    
    # Test imports
    import_ok, missing = test_imports()
    results['Dependencies'] = import_ok
    
    # Summary
    print_header("Integration Status Summary")
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:20} {status}")
    
    if missing:
        print_header("Missing Dependencies")
        print("Install with:")
        print(f"  pip install {' '.join(missing)}")
    
    all_passed = all(results.values()) and not missing
    
    if all_passed:
        print_header("✓ Integration Complete!")
        print("Ready to start:")
        print("  python start_ui.py")
    else:
        print_header("⚠ Integration Issues Found")
        print("Please resolve the failures above before starting.")
    
    print()
    return 0 if all_passed else 1

if __name__ == '__main__':
    sys.exit(main())
