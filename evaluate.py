"""BPB de um arquivo de texto (entregável da Atividade 1). Ver src/atividade1/cli/avaliar.py.

    python evaluate.py teste.txt --modelo vanilla-opt rope

Também funciona sem instalar o pacote (acrescenta `src/` ao caminho).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from atividade1.cli.avaliar import main  # noqa: E402

if __name__ == "__main__":
    main()
