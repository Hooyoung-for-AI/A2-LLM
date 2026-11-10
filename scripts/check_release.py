"""Validate this source-only release without importing GPU dependencies."""
import ast
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {'.py', '.md', '.yaml', '.yml', '.json', '.sh', '.txt'}
PRIVATE_PATH = re.compile(r'/(?:vepfs[^/]*|home|root|data[0-9]+)/')


def main():
    errors = []
    count = 0
    for path in sorted(ROOT.rglob('*')):
        rel = path.relative_to(ROOT)
        if '.git' in rel.parts:
            continue
        if path.is_symlink():
            errors.append(f'{rel}: symbolic link')
            continue
        if not path.is_file():
            continue
        count += 1
        if path.suffix not in ALLOWED and path.name != '.gitignore':
            errors.append(f'{rel}: not a source/config/document file')
            continue
        try:
            text = path.read_text(encoding='utf-8')
            if '\x00' in text:
                errors.append(f'{rel}: binary content')
            if PRIVATE_PATH.search(text):
                errors.append(f'{rel}: internal absolute path')
            if path.suffix == '.json':
                json.loads(text)
            if path.suffix == '.py':
                tree = ast.parse(text, filename=str(rel))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                        if node.module.split('.')[0] in {'modules', 'dataset', 'utils', 'lora_finetune'}:
                            target = ROOT.joinpath(*node.module.split('.'))
                            if not target.is_dir() and not target.with_suffix('.py').is_file():
                                errors.append(f'{rel}: missing import {node.module}')
        except (ValueError, SyntaxError, UnicodeError) as exc:
            errors.append(f'{rel}: {exc}')
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print(f'PASS: {count} source/config/document files; Python syntax, JSON, local imports and file types checked.')
    print('This does not validate GPU execution, dependencies, licenses or arbitrary embedded secrets.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
