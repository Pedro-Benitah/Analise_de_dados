import subprocess
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def executar(titulo, comando):
    print(f"\n== {titulo} ==", flush=True)
    resultado = subprocess.run(comando, cwd=RAIZ)
    if resultado.returncode != 0:
        print(f"FALHOU: {titulo} (código {resultado.returncode})", flush=True)
    return resultado.returncode == 0


def main():
    with tempfile.TemporaryDirectory() as pasta:
        etapas = [
            ("Testes automatizados", [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]),
            (
                "Notebook executado do zero",
                [
                    sys.executable,
                    "-m",
                    "jupyter",
                    "nbconvert",
                    "--to",
                    "notebook",
                    "--execute",
                    "--ExecutePreprocessor.timeout=600",
                    "--ExecutePreprocessor.kernel_name=python3",
                    "--output-dir",
                    pasta,
                    "Norm.ipynb",
                ],
            ),
        ]
        resultados = [executar(titulo, comando) for titulo, comando in etapas]
    print("\n== Resumo ==")
    for (titulo, _), aprovado in zip(etapas, resultados):
        print(f"{'OK    ' if aprovado else 'FALHOU'} {titulo}")
    return 0 if all(resultados) else 1


if __name__ == "__main__":
    sys.exit(main())
