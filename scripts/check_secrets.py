"""Busca patrones de secretos con `git grep` en el árbol de cada revisión (`git rev-list --all`).

Nunca imprime el valor encontrado: solo revisión, archivo, línea, tipo de patrón
y los 4 primeros caracteres seguidos de asteriscos. Los hallazgos se agrupan por
(archivo, tipo, texto enmascarado) con la primera revisión en que aparecen.

Complementa a gitleaks (ver docs/security.md). Revisa a mano cada coincidencia:
las asignaciones (`token = ...`) dan muchos falsos positivos.

Uso (desde la raíz del repo): `poetry run python scripts/check_secrets.py`
"""

import re
import subprocess
from collections import OrderedDict

PATTERNS = {
    'openai_key': r'sk-(proj-)?[A-Za-z0-9_-]{16,}',
    'langfuse_public': r'pk-lf-[A-Za-z0-9-]{8,}',
    'langfuse_secret': r'sk-lf-[A-Za-z0-9-]{8,}',
    'github_token': r'(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})',
    'huggingface_token': r'hf_[A-Za-z0-9]{20,}',
    'aws_access_key': r'AKIA[0-9A-Z]{16}',
    'slack_token': r'xox[bp]-[A-Za-z0-9-]{10,}',
    'private_key_block': r'-----BEGIN [A-Z ]*PRIVATE KEY-----',
    'bearer_header': r'Authorization:\s*Bearer\s+[A-Za-z0-9._-]{8,}',
    # Asignaciones con un valor literal de 8+ caracteres (sin espacios) entre comillas o tras = o :
    'suspicious_assignment': (
        r'(?i)(api[_-]?key|secret|password|passwd|token)[A-Za-z_]*["\']?\s*[:=]\s*'
        r'["\']?[A-Za-z0-9_\-+/.=]{8,}'
    ),
}


def git(*args: str) -> str:
    return subprocess.run(['git', *args], capture_output=True, text=True, check=False).stdout


def mask(text: str) -> str:
    return text[:4] + '*' * 8


revs = git('rev-list', '--all').split()
findings: OrderedDict = OrderedDict()
for name, pattern in PATTERNS.items():
    for rev in reversed(revs):  # de la más antigua a la más nueva: primera aparición
        out = git('grep', '-I', '-n', '-P', '-o', pattern, rev)
        for line in out.splitlines():
            # rev:archivo:línea:coincidencia
            _, path, lineno, match = line.split(':', 3)
            if name == 'suspicious_assignment':
                value = re.split(r'[:=]\s*["\']?', match, maxsplit=1)[-1]
                shown = f'{match.split("=")[0].split(":")[0].strip()[:30]} = {mask(value)}'
            else:
                shown = mask(match)
            key = (path, name, shown)
            if key not in findings:
                findings[key] = (rev[:8], lineno)

print(f'{len(revs)} revisions scanned, {len(PATTERNS)} patterns')
for (path, name, shown), (rev, lineno) in findings.items():
    print(f'{name:22} {path}:{lineno} (first in {rev})  {shown}')
print(f'{len(findings)} distinct matches')
