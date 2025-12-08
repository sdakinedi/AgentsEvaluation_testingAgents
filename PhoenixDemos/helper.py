# helper.py
import os
import yaml
import json
from typing import Dict, Any, Optional


def get_openai_api_key() -> str:
    """
    Get OpenAI API key from environment variable or config file
    
    Returns:
        str: OpenAI API key
    """
    # First try environment variable
    api_key = os.environ.get('OPENAI_API_KEY')
    if api_key:
        return api_key
    
    # Then try config file
    config_paths = [
        'config.yaml',
        'config.yml',
        'config.json',
        os.path.expanduser('~/.config/openai/config.yaml'),
        os.path.expanduser('~/.openai/config.yaml')
    ]
    
    for path in config_paths:
        if os.path.exists(path):
            try:
                if path.endswith('.json'):
                    with open(path, 'r') as f:
                        config = json.load(f)
                else:
                    with open(path, 'r') as f:
                        config = yaml.safe_load(f)
                
                if isinstance(config, dict) and 'api_key' in config:
                    return config['api_key']
            except Exception as e:
                print(f"Error reading config file {path}: {e}")
    
    raise ValueError("OpenAI API key not found in environment or config files")

def setup_environment(phoenix_api_key: Optional[str] = None) -> None:
    """
    Set up environment variables for Phoenix tracing
    
    Args:
        phoenix_api_key: Optional Phoenix API key (will use env var if not provided)
    """
    # Set Phoenix API key
    api_key = phoenix_api_key or os.environ.get('PHOENIX_API_KEY')
    if api_key:
        os.environ["PHOENIX_CLIENT_HEADERS"] = f"api_key={api_key}"
        os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "https://app.phoenix.arize.com"
    else:
        print("Warning: No Phoenix API key found for tracing")

def create_config_template(output_path: str = 'config_template.yaml') -> None:
    """
    Create a template configuration file
    
    Args:
        output_path: Path to save the template configuration
    """
    config = {
        'openai': {
            'api_key': 'your_openai_api_key_here'
        },
        'phoenix': {
            'api_key': 'your_phoenix_api_key_here',
            'project_name': 'software-testing-agent'
        }
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Configuration template created at {output_path}")